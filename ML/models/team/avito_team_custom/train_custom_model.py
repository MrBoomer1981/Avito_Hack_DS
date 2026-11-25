"""Переобучение teacher-student модели на кастомных признаках."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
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
    # Приводим listing_id к одному типу
    for df in [features, listings, surveys, verified]:
        df["listing_id"] = pd.to_numeric(df["listing_id"], errors="coerce").astype("Int64")
    
    # Восстанавливаем категорию
    listings["category"] = listings["category"].mask(
        listings["category_filled_from_title"].eq(1)
    )
    
    # Последний ответ опроса
    survey_last = surveys.sort_values("listing_id").drop_duplicates(
        subset="listing_id", keep="last"
    )
    
    # Присоединяем answer
    listings = listings.merge(
        survey_last[["listing_id", "answer"]],
        on="listing_id",
        how="left",
        validate="one_to_one",
    )
    listings["answer"] = listings["answer"].fillna(SURVEY_MISSING).astype(str)
    
    # Создаём seller_type_close_type
    listings["seller_type_close_type"] = (
        listings["seller_type"].astype(str) + " | " + listings["close_type"].astype(str)
    )
    
    # Объединяем features с listings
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
    
    # Добавляем is_deal из verified
    merged = merged.merge(verified[["listing_id", "is_deal"]], on="listing_id", how="left")
    
    # Слабые метки для teacher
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
    """Подготовка сырого DataFrame: категории как строки, числа как float."""
    result = df.copy()
    for col in cat_cols:
        if col in result.columns:
            result[col] = result[col].fillna(SURVEY_MISSING).astype(str)
    for col in numeric_cols:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0)
    return result


def train_teacher_student(
    df,
    teacher_features_numeric,
    teacher_features_cat,
    student_features_extra,
    verified_listing_ids,
    use_teacher=True,
    threshold=0.45,
    seed=42,
):
    """Обучение teacher и student как Pipeline."""
    teacher_all_features = list(teacher_features_numeric) + list(teacher_features_cat)
    
    # === TEACHER ===
    teacher = None
    teacher_features_list = []
    
    if use_teacher:
        teacher_data = df[df["weak_label"].notna()].copy()
        
        if len(teacher_data) < 50:
            print("Warning: слишком мало слабых меток. Пропускаем teacher.")
        else:
            # Готовим сырые данные
            X_tr = prepare_raw(teacher_data, teacher_features_numeric, teacher_features_cat)
            y_tr = teacher_data["weak_label"].astype(int)
            
            # Teacher = Pipeline
            teacher = Pipeline([
                ("preprocess", make_preprocess(teacher_features_numeric, teacher_features_cat)),
                ("model", LogisticRegression(
                    C=1.0, l1_ratio=1.0, solver="liblinear",
                    max_iter=2000, random_state=seed,
                )),
            ])
            teacher.fit(X_tr, y_tr)
            
            teacher_features_list = teacher_all_features
            teacher_proba = teacher.predict_proba(X_tr)[:, 1]
            train_auc = roc_auc_score(y_tr, teacher_proba)
            print(f"Teacher обучен на {len(teacher_data)} слабых метках")
            print(f"  ROC AUC (train): {train_auc:.4f}")
            if train_auc > 0.99:
                print("⚠️  ВНИМАНИЕ: утечка данных! Исключите признаки через --exclude-cols.")
    
    # === STUDENT ===
    student_data = df[df["listing_id"].isin(verified_listing_ids)].copy()
    student_base_features = list(teacher_all_features)
    
    # Вычисляем weak_without / weak_with
    if teacher is not None:
        X_for_teacher = prepare_raw(
            student_data, teacher_features_numeric, teacher_features_cat
        )
        score = teacher.decision_function(X_for_teacher)
        missing_mask = student_data["answer"].eq(SURVEY_MISSING).to_numpy()
        student_data["weak_without"] = score * missing_mask
        student_data["weak_with"] = score * ~missing_mask
    else:
        student_data["weak_without"] = 0.0
        student_data["weak_with"] = 0.0
    
    # Полный список признаков student
    student_features_list = student_base_features + ["weak_without", "weak_with"]
    student_features_list += [f for f in student_features_extra if f not in student_features_list]
    
    # Категориальные колонки student (те же, что у teacher)
    student_cat_cols = list(teacher_features_cat)
    # Числовые: всё остальное (включая weak_*)
    student_num_cols = [f for f in student_features_list if f not in student_cat_cols]
    
    # Готовим сырые данные для student
    X_student = prepare_raw(student_data, student_num_cols, student_cat_cols)
    y_student = student_data["is_deal"].astype(int)
    
    # Student = Pipeline
    student = Pipeline([
        ("preprocess", make_preprocess(student_num_cols, student_cat_cols)),
        ("model", LogisticRegression(
            C=1.0, l1_ratio=1.0, solver="liblinear",
            max_iter=2000, random_state=seed,
        )),
    ])
    student.fit(X_student, y_student)
    
    # Оценка student
    student_proba = student.predict_proba(X_student)[:, 1]
    student_pred = (student_proba >= threshold).astype(int)
    f1 = f1_score(y_student, student_pred)
    roc = roc_auc_score(y_student, student_proba)
    
    print(f"\nStudent обучен на {len(student_data)} verified метках")
    print(f"  F1@{threshold}: {f1:.4f}")
    print(f"  ROC AUC: {roc:.4f}")
    print(f"  TP: {((y_student == 1) & (student_pred == 1)).sum()}")
    print(f"  FP: {((y_student == 0) & (student_pred == 1)).sum()}")
    print(f"  FN: {((y_student == 1) & (student_pred == 0)).sum()}")
    
    # === Bundle ===
    # base_features: сырые имена (без weak_*), predict.py сам вычислит weak_*
    # teacher_features: сырые имена для teacher
    # student_features: сырые имена + weak_*
    bundle = {
        "base_features": teacher_all_features,
        "teacher_features": teacher_all_features if teacher is not None else [],
        "student_features": student_features_list,
        "teacher": teacher,
        "student": student,
        "threshold": threshold,
    }
    
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Переобучение модели на кастомных признаках")
    parser.add_argument("--features", type=Path, default=DEALS / "v7_team_custom__77_numeric" / "features.parquet")
    parser.add_argument("--listings", type=Path, default=CLEANED_DATA / "listings.csv")
    parser.add_argument("--surveys", type=Path, default=CLEANED_DATA / "surveys.csv")
    parser.add_argument("--verified", type=Path, default=CLEANED_DATA / "verified.csv")
    parser.add_argument("--output", type=Path, default=HERE / "model_custom.joblib")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--no-teacher", action="store_true")
    parser.add_argument("--exclude-cols", nargs="*", default=[])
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
    
    # Выбираем признаки для teacher
    cat_cols = ["answer", "close_type", "seller_type", "seller_type_close_type", "category"]
    skip = {"listing_id", "seller_id", "is_deal", "weak_label", "category_filled_from_title",
            "surveys_json", "answer"} | set(args.exclude_cols)
    numeric_cols = [
        c for c in df.columns
        if c not in skip and c not in cat_cols
        and df[c].dtype in ["float64", "int64", "uint8", "float32", "int32"]
    ]
    
    print(f"Признаки teacher: {len(numeric_cols)} числовых + {len(cat_cols)} категорий")
    print(f"  Числовые: {numeric_cols[:10]}...")
    print(f"  Категории: {cat_cols}")
    
    print("\nОбучение моделей...")
    bundle = train_teacher_student(
        df=df,
        teacher_features_numeric=numeric_cols,
        teacher_features_cat=cat_cols,
        student_features_extra=[],
        verified_listing_ids=set(verified["listing_id"]),
        use_teacher=not args.no_teacher,
        threshold=args.threshold,
    )
    
    joblib.dump(bundle, args.output)
    print(f"\nМодель сохранена в {args.output}")
    print(f"base_features ({len(bundle['base_features'])}): {bundle['base_features'][:5]}...")
    print(f"teacher_features ({len(bundle['teacher_features'])}): {bundle['teacher_features'][:5]}...")
    print(f"student_features ({len(bundle['student_features'])}): {bundle['student_features'][:5]}...")


if __name__ == "__main__":
    main()