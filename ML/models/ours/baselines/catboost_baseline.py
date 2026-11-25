"""Первый тест CatBoost на открытых метках Авито."""

import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold


ML_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = ML_DIR.parent / "DS" / "Shubin's_workspace" / "cleaned_data"
CATEGORICAL_FEATURES = ["category", "seller_type", "close_type", "answer"]
NUMERIC_FEATURES = [
    "views_total",
    "favorites_total",
    "phone_views_total",
    "chats_total",
    "messages_total",
]
SEED = 42
THRESHOLD = 0.5


def load_verified_listings(data_dir):
    listings = pd.read_csv(
        data_dir / "listings.csv",
        usecols=[
            "listing_id", "seller_id", "category", "category_filled_from_title",
            "seller_type", "close_type", *NUMERIC_FEATURES,
        ],
    )
    surveys = pd.read_csv(data_dir / "surveys.csv", usecols=["listing_id", "answer"])
    verified = pd.read_csv(data_dir / "verified.csv", usecols=["listing_id", "is_deal"])

    for name, table in (
        ("listings.csv", listings),
        ("surveys.csv", surveys),
        ("verified.csv", verified),
    ):
        if table["listing_id"].isna().any() or not table["listing_id"].is_unique:
            raise ValueError(f"{name}: listing_id должен быть заполнен и уникален.")
    if not verified["listing_id"].isin(listings["listing_id"]).all():
        raise ValueError("В verified.csv есть listing_id, которых нет в listings.csv.")
    if set(verified["is_deal"]) != {0, 1}:
        raise ValueError("verified.csv должен содержать оба класса, 0 и 1, без пропусков.")

    # В первом прогоне используем исходную категорию, как в парном пилоте.
    listings["category"] = listings["category"].mask(
        listings["category_filled_from_title"].eq(1)
    )
    features = listings.merge(surveys, on="listing_id", how="left", validate="one_to_one")
    labeled = features.merge(verified, on="listing_id", validate="one_to_one")
    if labeled["seller_id"].isna().any():
        raise ValueError("Для разбиения по продавцам у всех размеченных строк нужен seller_id.")
    return labeled.sort_values("listing_id").reset_index(drop=True)


def cross_validate(labeled):
    features = labeled[CATEGORICAL_FEATURES + NUMERIC_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].fillna("Нет данных").astype(str)

    labels = labeled["is_deal"]
    sellers = labeled["seller_id"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    predictions = labeled[
        ["listing_id", "seller_id", "category", "close_type", "answer", "is_deal"]
    ].copy()
    predictions["fold"] = 0
    predictions["prob_deal"] = float("nan")
    for fold, (train, valid) in enumerate(splitter.split(features, labels, sellers), start=1):
        model = CatBoostClassifier(
            depth=4,
            iterations=300,
            learning_rate=0.05,
            l2_leaf_reg=5,
            boosting_type="Ordered",
            loss_function="Logloss",
            random_seed=SEED,
            thread_count=4,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(
            features.iloc[train],
            labels.iloc[train],
            cat_features=CATEGORICAL_FEATURES,
        )
        predictions.loc[valid, "fold"] = fold
        predictions.loc[valid, "prob_deal"] = model.predict_proba(features.iloc[valid])[:, 1]

    predictions["predicted_is_deal"] = predictions["prob_deal"].ge(THRESHOLD).astype(int)
    return predictions


def print_metrics(predictions):
    actual = predictions["is_deal"]
    predicted = predictions["predicted_is_deal"]
    f1 = f1_score(actual, predicted, zero_division=0)
    shares = predictions.groupby("category").agg(
        listings=("is_deal", "size"),
        actual_share=("is_deal", "mean"),
        predicted_share=("predicted_is_deal", "mean"),
    )
    shares["error_pp"] = 100 * (shares["predicted_share"] - shares["actual_share"])
    cat_share_mae = shares["error_pp"].abs().mean() / 100
    f1_points = 20 * min(1.0, max(0.0, (f1 - 0.60) / 0.25))

    print(f"F1 ({len(predictions)} объявлений): {f1:.4f}")
    if pd.notna(cat_share_mae):
        share_points = 10 * min(1.0, max(0.0, (0.15 - cat_share_mae) / 0.14))
        category_rows = shares["listings"].sum()
        print(f"CatShareMAE ({category_rows} с исходной категорией): {cat_share_mae:.4f}")
        print(f"Локальный балл Авито: {f1_points + share_points:.2f} / 30")
    print(f"Сделок найдено: {((actual == 1) & (predicted == 1)).sum()}")
    print(f"Сделок пропущено: {((actual == 1) & (predicted == 0)).sum()}")
    print(f"Ложных срабатываний: {((actual == 0) & (predicted == 1)).sum()}")
    for fold, rows in predictions.groupby("fold"):
        fold_f1 = f1_score(rows["is_deal"], rows["predicted_is_deal"], zero_division=0)
        print(f"Фолд {fold}: F1={fold_f1:.4f}, n={len(rows)}")
    for title, mask in (
        ("Без ответа опроса", predictions["answer"].isna()),
        ("Истёк срок", predictions["close_type"].eq("истёк срок")),
    ):
        if mask.any():
            slice_f1 = f1_score(actual[mask], predicted[mask], zero_division=0)
            print(f"{title}: F1={slice_f1:.4f}, n={mask.sum()}")
    print("\nДоли сделок и отклонение прогноза по категориям (error_pp — п.п.):")
    print(shares.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=ML_DIR / "catboost_baseline_results")
    args = parser.parse_args()

    labeled = load_verified_listings(args.data_dir)
    predictions = cross_validate(labeled)
    print_metrics(predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions[["listing_id", "seller_id", "fold"]].to_csv(
        args.output_dir / "folds.csv", index=False
    )
    predictions.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    print(f"Результаты сохранены в {args.output_dir}")


if __name__ == "__main__":
    main()
