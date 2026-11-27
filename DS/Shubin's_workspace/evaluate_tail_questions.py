"""Сравнить V10 и исходные признаки на сохранённых разбиениях команды."""
import sys

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone

from verified_tail_questions import HERE, MODEL, FEATURE, verified_rows

sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(MODEL.parent / "avito_team_bundle"))
from predict import student_features
from run_model import metrics


def frame(table):
    return pd.DataFrame(table.to_dict(as_series=False)).set_index("listing_id").sort_index()


def evaluate():
    bundle = joblib.load(MODEL / "model.joblib")
    folds = pd.read_csv(MODEL.parents[2] / "results/v6_team_weak_teacher/oof_predictions.csv")
    original = frame(verified_rows())
    updated = frame(pl.read_parquet(HERE / "verified_tail_questions.parquet"))
    pd.testing.assert_frame_equal(original.drop(columns=FEATURE), updated.drop(columns=FEATURE))
    results = []
    for name, table in (("original", original), ("v10", updated)):
        x = student_features(table[bundle["base_features"]], bundle["teacher"], bundle["teacher_features"])
        for seed, rows in folds.groupby("seed"):
            split = rows.set_index("listing_id").loc[table.index]
            assert np.array_equal(table.is_deal, split.is_deal)
            masks = np.array([split.category.eq(c) for c in split.category.dropna().unique()]).astype(int)
            for repeats in (1, 2):
                predictions = np.zeros(len(table), dtype=int)
                for fold in sorted(split.fold.unique()):
                    test = split.fold.eq(fold)
                    assert set(table.seller_id[test]).isdisjoint(table.seller_id[~test])
                    model = clone(bundle["student"]).fit(
                        pd.concat([x[~test]] * repeats), pd.concat([table.is_deal[~test]] * repeats)
                    )
                    predictions[test] = model.predict_proba(x[test])[:, 1] >= bundle["threshold"]
                f1, mae, score = metrics(table.is_deal.to_numpy(), predictions, masks)[0]
                results.append((name, repeats, seed, f1, mae, score))
    return pd.DataFrame(results, columns=["variant", "repeats", "seed", "f1", "category_mae", "score"])


if __name__ == "__main__":
    print(evaluate().groupby(["variant", "repeats"])[["f1", "category_mae", "score"]].mean())
