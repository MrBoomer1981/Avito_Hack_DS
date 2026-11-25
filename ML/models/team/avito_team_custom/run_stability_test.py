"""Тест устойчивости модели на 10 разных сидах разбиения."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

HERE = Path(__file__).resolve().parent
DEALS = HERE.parents[3] / "deals"
CLEANED_DATA = DEALS / "v1_cleaned_csv"
SURVEY_MISSING = "Нет данных"


def load_data(features_path, listings_path, surveys_path, verified_path):
    """Загрузка данных."""
    features = pd.read_parquet(features_path)
    listings = pd.read_csv(
        listings_path,
        usecols=[
            "listing_id", "seller_id", "seller_type", "close_type",
            "category", "category_filled_from_title",
        ],
    )
    surveys = pd.read_csv(surveys_path, usecols=["listing_id", "answer"])
    verified = pd.read_csv(verified_path, usecols=["listing_id", "is_deal"])
    return features, listings, surveys, verified


def prepare_features(features, listings, surveys, verified):
    """Подготовка признаков."""
    for df in [features, listings, surveys, verified]:
        df["listing_id"] = pd.to_numeric(df["listing_id"], errors="coerce").astype("Int64")
    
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
    
    merged = features.merge(
        listings[
            [
                "listing_id", "answer", "seller_type", "close_type",
                "seller_type_close_type", "category", "seller_id",
            ]
        ],
        on="listing_id",
        how="left",
        validate="one_to_one",
    )
    
    merged = merged.merge(verified[["listing_id", "is_deal"]], on="listing_id", how="left")
    merged["weak_label"] = (merged["answer"] == "Продал на Авито").astype(int)
    has_answer = merged["answer"] != SURVEY_MISSING
    merged.loc[~has_answer, "weak_label"] = np.nan
    
    return merged


def make_preprocess(numeric_cols, cat_cols):
    """ColumnTransformer: OneHot для категорий, impute+scale для чисел."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def prepare_raw(df, numeric_cols, cat_cols):
    """Подготовка сырого DataFrame."""
    result = df.copy()
    for col in cat_cols:
        if col in result.columns:
            result[col] = result[col].fillna(SURVEY_MISSING).astype(str)
    for col in numeric_cols:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)
    return result


def train_teacher_student_fold(
    train_df, val_df,
    teacher_features_numeric, teacher_features_cat,
    threshold, seed,
):
    """Обучить teacher и student на одном фолде."""
    teacher_all_features = list(teacher_features_numeric) + list(teacher_features_cat)
    
    # === TEACHER ===
    # Teacher обучается только на train фолде, где есть weak_label
    teacher_data = train_df[train_df["weak_label"].notna()].copy()
    teacher = None
    
    if len(teacher_data) >= 50:
        X_tr = prepare_raw(teacher_data, teacher_features_numeric, teacher_features_cat)
        y_tr = teacher_data["weak_label"].astype(int)
        
        teacher = Pipeline([
            ("preprocess", make_preprocess(teacher_features_numeric, teacher_features_cat)),
            ("model", LogisticRegression(
                C=1.0, l1_ratio=1.0, solver="liblinear",
                max_iter=2000, random_state=seed,
            )),
        ])
        teacher.fit(X_tr, y_tr)
    
    # === STUDENT ===
    student_cat_cols = list(teacher_features_cat)
    student_base_features = list(teacher_all_features)
    
    # Вычисляем weak_without / weak_with для val_df
    if teacher is not None:
        X_for_teacher = prepare_raw(val_df, teacher_features_numeric, teacher_features_cat)
        score = teacher.decision_function(X_for_teacher)
        missing_mask = val_df["answer"].eq(SURVEY_MISSING).to_numpy()
        val_df = val_df.copy()
        val_df["weak_without"] = score * missing_mask
        val_df["weak_with"] = score * ~missing_mask
    else:
        val_df = val_df.copy()
        val_df["weak_without"] = 0.0
        val_df["weak_with"] = 0.0
    
    student_features_list = student_base_features + ["weak_without", "weak_with"]
    student_num_cols = [f for f in student_features_list if f not in student_cat_cols]
    
    # Student обучается на train_df (где is_deal не NaN)
    X_student_train = prepare_raw(train_df, student_num_cols, student_cat_cols)
    y_student_train = train_df["is_deal"].astype(int)
    
    student = Pipeline([
        ("preprocess", make_preprocess(student_num_cols, student_cat_cols)),
        ("model", LogisticRegression(
            C=1.0, l1_ratio=1.0, solver="liblinear",
            max_iter=2000, random_state=seed,
        )),
    ])
    student.fit(X_student_train, y_student_train)
    
    # Предсказания на val_df
    X_student_val = prepare_raw(val_df, student_num_cols, student_cat_cols)
    student_proba = student.predict_proba(X_student_val)[:, 1]
    student_pred = (student_proba >= threshold).astype(int)
    
    return student_pred, student_proba, val_df["is_deal"].astype(int).values


def run_single_seed(df, seed, threshold, teacher_features_numeric, teacher_features_cat):
    """Запустить 5-fold CV для одного сида."""
    # ВАЖНО: CV делаем только на размеченных данных (is_deal не NaN)
    labeled = df[df["is_deal"].notna()].copy()
    
    if len(labeled) == 0:
        return None, None
    
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    
    oof_preds = []
    fold_metrics = []
    
    for fold, (train_idx, val_idx) in enumerate(splitter.split(
        labeled, labeled["is_deal"], labeled["seller_id"]
    ), start=1):
        train_df = labeled.iloc[train_idx]
        val_df = labeled.iloc[val_idx]
        
        pred, proba, y_true = train_teacher_student_fold(
            train_df, val_df,
            teacher_features_numeric, teacher_features_cat,
            threshold, seed,
        )
        
        val_with_labels = val_df.copy()
        val_with_labels["predicted_is_deal"] = pred
        val_with_labels["probability"] = proba
        
        oof_preds.append(val_with_labels)
        
        f1 = f1_score(y_true, pred, zero_division=0)
        roc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else np.nan
        fold_metrics.append({"fold": fold, "f1": f1, "roc_auc": roc, "n": len(y_true)})
    
    if not oof_preds:
        return None, None
    
    oof_df = pd.concat(oof_preds, ignore_index=True)
    metrics_df = pd.DataFrame(fold_metrics)
    
    return oof_df, metrics_df


def category_shares(predictions_df):
    """Вычислить доли сделок по категориям."""
    shares = predictions_df.groupby("category").agg(
        listings=("is_deal", "size"),
        actual_share=("is_deal", "mean"),
        predicted_share=("predicted_is_deal", "mean"),
    )
    shares["error_pp"] = 100 * (shares["predicted_share"] - shares["actual_share"])
    return shares


def quality_metrics(predictions_df):
    """Вычислить F1 и CatShareMAE."""
    f1 = f1_score(predictions_df["is_deal"], predictions_df["predicted_is_deal"], zero_division=0)
    error_pp = category_shares(predictions_df)["error_pp"]
    cat_share_mae = error_pp.abs().mean() / 100
    return f1, cat_share_mae


def avito_score(f1, cat_share_mae):
    """Вычислить локальный балл Авито."""
    f1_points = 20 * min(1.0, max(0.0, (f1 - 0.60) / 0.25))
    share_points = 10 * min(1.0, max(0.0, (0.15 - cat_share_mae) / 0.14))
    return f1_points + share_points


def main():
    parser = argparse.ArgumentParser(description="Тест устойчивости модели на разных сидах")
    parser.add_argument("--features", type=Path, default=DEALS / "v7_team_custom__77_numeric" / "features.parquet")
    parser.add_argument("--listings", type=Path, default=CLEANED_DATA / "listings.csv")
    parser.add_argument("--surveys", type=Path, default=CLEANED_DATA / "surveys.csv")
    parser.add_argument("--verified", type=Path, default=CLEANED_DATA / "verified.csv")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--seeds", nargs="*", type=int, default=None,
                        help="Список сидов (по умолчанию: 42, 123, 456, ...)")
    parser.add_argument("--exclude-cols", nargs="*", default=[],
                        help="Колонки для исключения из признаков")
    parser.add_argument("--output", type=Path, default=HERE / "stability_results.csv")
    args = parser.parse_args()
    
    print("Загрузка данных...")
    features, listings, surveys, verified = load_data(
        args.features, args.listings, args.surveys, args.verified
    )
    
    print(f"Features: {len(features)} строк, {len(features.columns)} колонок")
    print(f"Listings: {len(listings)} строк")
    print(f"Surveys: {len(surveys)} строк")
    print(f"Verified: {len(verified)} строк (сделок: {verified['is_deal'].sum()})")
    
    print("\nПодготовка признаков...")
    df = prepare_features(features, listings, surveys, verified)
    
    # Выбираем признаки
    cat_cols = ["answer", "close_type", "seller_type", "seller_type_close_type", "category"]
    skip = {"listing_id", "seller_id", "is_deal", "weak_label", "category_filled_from_title",
            "surveys_json", "answer"} | set(args.exclude_cols)
    numeric_cols = [
        c for c in df.columns
        if c not in skip and c not in cat_cols
        and df[c].dtype in ["float64", "int64", "uint8", "float32", "int32"]
    ]
    
    print(f"Признаки: {len(numeric_cols)} числовых + {len(cat_cols)} категорий")
    
    # Список сидов
    if args.seeds:
        seeds = args.seeds
    else:
        seeds = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021][:args.n_seeds]
    
    print(f"\nЗапуск теста устойчивости на {len(seeds)} сидах...")
    print(f"Порог: {args.threshold}")
    print("=" * 80)
    
    all_results = []
    
    for seed in seeds:
        print(f"\nSeed {seed}:")
        oof_df, metrics_df = run_single_seed(
            df, seed, args.threshold, numeric_cols, cat_cols
        )
        
        if oof_df is None or len(oof_df) == 0:
            print(f"  Нет данных для seed {seed}")
            continue
        
        # Общие метрики
        f1, cat_share_mae = quality_metrics(oof_df)
        score = avito_score(f1, cat_share_mae)
        roc = roc_auc_score(oof_df["is_deal"], oof_df["probability"])
        
        print(f"  F1: {f1:.4f}")
        print(f"  ROC AUC: {roc:.4f}")
        print(f"  CatShareMAE: {cat_share_mae:.4f}")
        print(f"  Avito Score: {score:.2f} / 30")
        print(f"  TP: {((oof_df['is_deal'] == 1) & (oof_df['predicted_is_deal'] == 1)).sum()}")
        print(f"  FP: {((oof_df['is_deal'] == 0) & (oof_df['predicted_is_deal'] == 1)).sum()}")
        print(f"  FN: {((oof_df['is_deal'] == 1) & (oof_df['predicted_is_deal'] == 0)).sum()}")
        
        # Метрики по фолдам
        if metrics_df is not None and len(metrics_df) > 0:
            print(f"  Fold F1: {metrics_df['f1'].mean():.4f} ± {metrics_df['f1'].std():.4f}")
        
        all_results.append({
            "seed": seed,
            "f1": f1,
            "roc_auc": roc,
            "cat_share_mae": cat_share_mae,
            "avito_score": score,
            "tp": ((oof_df["is_deal"] == 1) & (oof_df["predicted_is_deal"] == 1)).sum(),
            "fp": ((oof_df["is_deal"] == 0) & (oof_df["predicted_is_deal"] == 1)).sum(),
            "fn": ((oof_df["is_deal"] == 1) & (oof_df["predicted_is_deal"] == 0)).sum(),
            "n_samples": len(oof_df),
        })
    
    # Сводная таблица
    results_df = pd.DataFrame(all_results)
    
    print("\n" + "=" * 80)
    print("СВОДНАЯ СТАТИСТИКА ПО ВСЕМ СИДАМ")
    print("=" * 80)
    print(results_df.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("СТАТИСТИКА УСТОЙЧИВОСТИ")
    print("=" * 80)
    for metric in ["f1", "roc_auc", "cat_share_mae", "avito_score"]:
        mean_val = results_df[metric].mean()
        std_val = results_df[metric].std()
        min_val = results_df[metric].min()
        max_val = results_df[metric].max()
        print(f"{metric:15s}: mean={mean_val:.4f}, std={std_val:.4f}, min={min_val:.4f}, max={max_val:.4f}")
    
    # Сохранение результатов
    results_df.to_csv(args.output, index=False)
    print(f"\nРезультаты сохранены в {args.output}")


if __name__ == "__main__":
    main()