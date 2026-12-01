"""Парная проверка добавленного чата против точного повтора на разбиениях команды."""
import sys
import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone

from synthesize_verified import HERE, MODEL
from verified_side_chats import build, copies, load_chats

sys.path.insert(0, str(MODEL))
sys.path.insert(0, str(MODEL.parent / "avito_team_bundle"))
from predict import student_features
from run_model import metrics


def frame(table):
    return pd.DataFrame(table.to_dict(as_series=False)).set_index("listing_id")


def evaluate():
    bundle = joblib.load(MODEL / "model.joblib")

    def encode(table):
        return student_features(table[bundle["base_features"]], bundle["teacher"], bundle["teacher_features"])

    gold = build()
    data = load_chats(gold)
    base = frame(gold)
    encoded = encode(base)
    folds = pd.read_csv(MODEL.parents[2] / "results/v6_team_weak_teacher/oof_predictions.csv")
    results = []
    for seed, split in folds.groupby("seed"):
        split = split.set_index("listing_id").loc[base.index]
        assert split.is_deal.equals(base.is_deal)
        masks = np.array([split.category.eq(c) for c in split.category.dropna().unique()]).astype(int)
        predictions = {key: np.zeros(len(split), dtype=int) for key in ("repeat", "chat")}
        for fold in sorted(split.fold.unique()):
            test = split.fold.eq(fold)
            train = base.loc[~test]
            assert set(train.seller_id).isdisjoint(base.seller_id[test])
            table = copies(gold.filter(pl.col("listing_id").is_in(train.index.tolist())), data)
            variants = frame(table).set_index("source_listing_id").loc[train.index]
            assert set(variants.donor_listing_id.dropna()).issubset(train.index)
            assert variants.is_deal.equals(train.is_deal)
            original = encoded.loc[~test]
            labels = pd.concat([train.is_deal, train.is_deal])
            for name, second in (("repeat", original), ("chat", encode(variants))):
                estimator = clone(bundle["student"]).fit(pd.concat([original, second]), labels)
                prob = estimator.predict_proba(encoded.loc[test])[:, 1]
                predictions[name][test] = prob >= bundle["threshold"]
        for name, pred in predictions.items():
            f1, mae, score = metrics(base.is_deal.to_numpy(), pred, masks)[0]
            results.append(dict(seed=seed, variant=name, f1=f1, category_mae=mae, score=score))
    return pd.DataFrame(results)


if __name__ == "__main__":
    result = evaluate()
    result.to_csv(HERE / "side_chat_scores.csv", index=False)
    print(result.groupby("variant")[["f1", "category_mae", "score"]].mean())
    print(result.pivot(index="seed", columns="variant", values="score"))
