"""Predict deal labels from the Avito release feature table."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import polars as pl
from sklearn.metrics import f1_score


HERE = Path(__file__).resolve().parent
DEALS = HERE.parents[3] / "deals"
CLEANED_DATA = DEALS / "v1_cleaned_csv"
SURVEY_MISSING = "Нет данных"
# ВАЖНО: все категориальные признаки из base_features
CATEGORICAL = ("answer", "close_type", "seller_type", "seller_type_close_type", "category", "chat_depth_state")


def student_features(base, teacher, teacher_fields):
    score = teacher.decision_function(base[teacher_fields])
    missing = base["answer"].eq(SURVEY_MISSING).to_numpy()
    return base.assign(weak_without=score * missing, weak_with=score * ~missing)


def enrich_with_categories(frame, listings_path, surveys_path):
    """Добавить категориальные признаки из listings.csv и surveys.csv."""
    if listings_path is None or surveys_path is None:
        return frame

    listings = pd.read_csv(
        listings_path,
        usecols=[
            "listing_id", "seller_id", "seller_type", "close_type",
            "category", "category_filled_from_title",
        ],
    )
    listings["listing_id"] = pd.to_numeric(listings["listing_id"], errors="coerce").astype("Int64")

    surveys = pd.read_csv(surveys_path, usecols=["listing_id", "answer"])
    surveys["listing_id"] = pd.to_numeric(surveys["listing_id"], errors="coerce").astype("Int64")

    frame["listing_id"] = pd.to_numeric(frame["listing_id"], errors="coerce").astype("Int64")

    listings["category"] = listings["category"].mask(
        listings["category_filled_from_title"].eq(1)
    )

    survey_last = surveys.sort_values("listing_id").drop_duplicates(
        subset="listing_id", keep="last"
    )

    listings = listings.merge(
        survey_last[["listing_id", "answer"]],
        on="listing_id",
        how="left",
        validate="one_to_one",
    )
    listings["answer"] = listings["answer"].fillna(SURVEY_MISSING).astype(str)

    listings["seller_type_close_type"] = (
        listings["seller_type"].astype(str) + " | " + listings["close_type"].astype(str)
    )

    frame = frame.merge(
        listings[
            [
                "listing_id", "answer", "seller_type", "close_type",
                "seller_type_close_type", "category",
            ]
        ],
        on="listing_id",
        how="left",
        validate="one_to_one",
    )

    return frame


def predict_frame(frame, bundle, include_scores=False):
    columns = bundle["base_features"]
    missing = {"listing_id", *columns} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing input columns: {', '.join(sorted(missing))}")
    ids = frame["listing_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("listing_id must be present and unique.")
    base = frame[columns].copy()
    for key in columns:
        if key in CATEGORICAL:
            values = base[key].astype("string")
            base[key] = values.mask(values.eq("")).fillna(SURVEY_MISSING).astype(str)
        else:
            base[key] = pd.to_numeric(base[key], errors="raise")
    values = student_features(base, bundle["teacher"], bundle["teacher_features"])
    probability = bundle["student"].predict_proba(values[bundle["student_features"]])[:, 1]
    result = pd.DataFrame({
        "listing_id": ids.to_numpy(),
        "is_deal": (probability >= bundle["threshold"]).astype("int8"),
    })
    if include_scores:
        result["deal_probability"] = probability
    return result


def category_shares(predictions):
    shares = predictions.groupby("category").agg(
        listings=("is_deal", "size"),
        actual_share=("is_deal", "mean"),
        predicted_share=("predicted_is_deal", "mean"),
    )
    shares["error_pp"] = 100 * (shares["predicted_share"] - shares["actual_share"])
    return shares


def quality_metrics(predictions):
    f1 = f1_score(predictions["is_deal"], predictions["predicted_is_deal"], zero_division=0)
    error_pp = category_shares(predictions)["error_pp"]
    return f1, error_pp.abs().mean() / 100


def avito_score(f1, cat_share_mae):
    f1_points = 20 * min(1.0, max(0.0, (f1 - 0.60) / 0.25))
    share_points = 10 * min(1.0, max(0.0, (0.15 - cat_share_mae) / 0.14))
    return f1_points + share_points


def print_metrics(predictions):
    actual = predictions["is_deal"]
    predicted = predictions["predicted_is_deal"]
    shares = category_shares(predictions)
    f1, cat_share_mae = quality_metrics(predictions)
    print(f"F1 ({len(predictions)} объявлений): {f1:.4f}")
    if pd.notna(cat_share_mae):
        category_rows = shares["listings"].sum()
        print(f"CatShareMAE ({category_rows} с исходной категорией): {cat_share_mae:.4f}")
        print(f"Локальный балл Авито: {avito_score(f1, cat_share_mae):.2f} / 30")
    print(f"Сделок найдено: {((actual == 1) & (predicted == 1)).sum()}")
    print(f"Сделок пропущено: {((actual == 1) & (predicted == 0)).sum()}")
    print(f"Ложных срабатываний: {((actual == 0) & (predicted == 1)).sum()}")
    print("\nДоли сделок и отклонение прогноза по категориям (error_pp — п.п.):")
    print(shares.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEALS / "v7_team_custom__77_numeric" / "features.parquet")
    parser.add_argument("--model", type=Path, default=HERE / "model_custom.joblib")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--with-scores", action="store_true")
    parser.add_argument("--listings", type=Path, default=CLEANED_DATA / "listings.csv")
    parser.add_argument("--surveys", type=Path, default=CLEANED_DATA / "surveys.csv")
    parser.add_argument("--verified", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=HERE / "predictions_stats")
    args = parser.parse_args()

    bundle = joblib.load(args.model)

    if args.features.suffix.lower() == ".csv":
        frame = pd.read_csv(args.features, dtype={key: "string" for key in CATEGORICAL})
    else:
        frame = pd.DataFrame(pl.read_parquet(args.features).to_dict(as_series=False))

    frame = enrich_with_categories(frame, args.listings, args.surveys)

    result = predict_frame(frame, bundle, include_scores=args.with_scores)
    result.to_csv(args.output, index=False)
    print(f"Rows: {len(result)}, deal labels: {int(result['is_deal'].sum())}, threshold: {bundle['threshold']:.2f}")
    print(args.output.resolve())

    OUTPUT_DIR = args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("БАЗОВАЯ СТАТИСТИКА ПРЕДСКАЗАНИЙ")
    print("=" * 60)
    total = len(result)
    deals = int(result["is_deal"].sum())
    non_deals = total - deals
    print(f"Всего объявлений: {total}")
    print(f"Предсказано сделок (is_deal=1): {deals} ({deals/total*100:.1f}%)")
    print(f"Предсказано без сделки (is_deal=0): {non_deals} ({non_deals/total*100:.1f}%)")
    if args.with_scores and "deal_probability" in result.columns:
        print(f"\nСтатистика вероятностей:")
        print(f"  min: {result['deal_probability'].min():.4f}")
        print(f"  max: {result['deal_probability'].max():.4f}")
        print(f"  mean: {result['deal_probability'].mean():.4f}")
        print(f"  median: {result['deal_probability'].median():.4f}")

    if args.verified is not None and args.listings is not None:
        print("\n" + "=" * 60)
        print("ПОЛНАЯ СТАТИСТИКА (с истинными метками)")
        print("=" * 60)

        verified = pd.read_csv(args.verified, usecols=["listing_id", "is_deal"])
        verified["listing_id"] = pd.to_numeric(verified["listing_id"], errors="coerce").astype("Int64")

        stats_df = result.merge(verified, on="listing_id", how="inner", suffixes=("_pred", "_true"))
        stats_df = stats_df.rename(columns={"is_deal_true": "is_deal", "is_deal_pred": "predicted_is_deal"})

        listings = pd.read_csv(
            args.listings,
            usecols=["listing_id", "category", "category_filled_from_title"],
        )
        listings["listing_id"] = pd.to_numeric(listings["listing_id"], errors="coerce").astype("Int64")
        listings["category"] = listings["category"].mask(listings["category_filled_from_title"].eq(1))
        stats_df = stats_df.merge(listings[["listing_id", "category"]], on="listing_id", how="left")

        if len(stats_df) == 0:
            print("Внимание: не удалось сопоставить предсказания с verified.csv")
        else:
            print_metrics(stats_df)

            stats_df.to_csv(OUTPUT_DIR / "predictions_with_labels.csv", index=False)
            shares = category_shares(stats_df)
            shares.to_csv(OUTPUT_DIR / "category_shares.csv")
            print(f"\nСтатистика сохранена в {OUTPUT_DIR}")
    else:
        print("\nДля полной статистики (F1, CatShareMAE) передайте:")
        print("  --verified path/to/verified.csv")
        print("  --listings path/to/listings.csv")

    basic_stats = pd.DataFrame({
        "metric": ["total", "deals_predicted", "non_deals_predicted", "deal_ratio", "threshold"],
        "value": [total, deals, non_deals, deals/total, bundle["threshold"]]
    })
    basic_stats.to_csv(OUTPUT_DIR / "basic_stats.csv", index=False)
    print(f"\nБазовая статистика сохранена в {OUTPUT_DIR / 'basic_stats.csv'}")


if __name__ == "__main__":
    main()