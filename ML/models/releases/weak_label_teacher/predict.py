"""Predict deal labels from the Avito release feature table."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
import polars as pl


HERE = Path(__file__).resolve().parent
SURVEY_MISSING = "Нет данных"
CATEGORICAL = ("answer", "close_type", "seller_type_close_type", "chat_depth_state")


def student_features(base, teacher, teacher_fields):
    score = teacher.decision_function(base[teacher_fields])
    missing = base["answer"].eq(SURVEY_MISSING).to_numpy()
    return base.assign(weak_without=score * missing, weak_with=score * ~missing)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=HERE / "features.parquet")
    parser.add_argument("--model", type=Path, default=HERE / "model.joblib")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--with-scores", action="store_true")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    if args.features.suffix.lower() == ".csv":
        frame = pd.read_csv(args.features, dtype={key: "string" for key in CATEGORICAL})
    else:
        frame = pd.DataFrame(pl.read_parquet(args.features).to_dict(as_series=False))
    result = predict_frame(frame, bundle, include_scores=args.with_scores)
    result.to_csv(args.output, index=False)
    print(f"Rows: {len(result)}, deal labels: {int(result['is_deal'].sum())}, threshold: {bundle['threshold']:.2f}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
