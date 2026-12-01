"""Test adding noisy survey labels to the Avito 14+2 classifier."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from check_features import pattern
from compare_forward import windows
from optimize_avito import derived_signals, feature_sets
from test_dialog_signals import dialog_features


SURVEY = {
    "Продал на Авито": 1,
    "Продал в другом месте": 0,
    "Передумал продавать": 0,
    "Другая причина": 0,
}
OTHER = "Другая причина"
GOLD = "gold_current"
GOLD_NO_SURVEY = "gold_without_survey"
RATIOS = {"weak_25": .25, "weak_50": .50, "weak_100": 1.00}
VARIANTS = (GOLD, GOLD_NO_SURVEY, *RATIOS, "weak_50_no_other", "weak_prior", "weak_prior_no_survey")
DIALOG = ("median_first_seller_reply_log_min", "tail_unanswered_question_share")


def read_training(root, bundle, model, *, full_catalog=False):
    source = root / model.PROJECT_DATA
    frame = pl.read_parquet(
        source / "listings.parquet",
        columns=["listing_id", "seller_id", "category", "category_filled_from_title",
                 "seller_type", "close_type", "closed_at", "is_deal", "dates_swapped", "surveys_json",
                 "chats_total", "messages_total"],
    ).with_columns(
        pl.col("surveys_json").str.json_path_match("$[0].answer").alias("answer"),
        pl.col("closed_at").str.to_datetime(),
    ).with_columns(pl.col("answer").replace_strict(SURVEY, default=None, return_dtype=pl.Int8).alias("weak_label"))
    if not full_catalog:
        frame = frame.filter(pl.col("is_deal").is_not_null() | pl.col("weak_label").is_not_null())
    gold_audit = frame.filter(pl.col("is_deal").is_not_null() & pl.col("weak_label").is_not_null())
    label_audit = gold_audit.group_by("answer").agg(
        pl.len().alias("checked"), (pl.col("is_deal") == pl.col("weak_label")).sum().alias("agree"),
    ).sort("answer").to_dicts()
    raw = pd.DataFrame(frame.drop("surveys_json").to_dict(as_series=False))
    flags = model.extract_buyer_flags(source, raw.loc[raw.dates_swapped.ne(1), "listing_id"])
    raw = raw.join(flags, on="listing_id", validate="one_to_one")
    raw[list(model.BUYER_FLAGS)] = raw[list(model.BUYER_FLAGS)].fillna(0).astype("int8")
    ready = model.read_table(
        bundle / "deals", "features.parquet",
        ["listing_id", *model.HOUR, *model.RATIO, "sold_then_available"], ["listing_id"],
    )
    raw = raw.merge(ready, on="listing_id", how="left", validate="one_to_one")
    if raw[[*model.HOUR, *model.RATIO, "sold_then_available"]].isna().any().any():
        raise ValueError("Some listings are missing from the engineered feature table.")
    raw = raw.astype({"listing_id": "int64", "seller_id": "int64"}).sort_values("listing_id").reset_index(drop=True)
    raw["closed_at"] = pd.to_datetime(raw["closed_at"])
    raw["category"] = raw["category"].mask(raw.category_filled_from_title.eq(1))
    for field in ("seller_type", "close_type", "answer"):
        raw[field] = raw[field].fillna("Нет данных").astype(str)
    raw["seller_type_close_type"] = raw.seller_type + " | " + raw.close_type
    raw["chat_depth_state"] = pattern(raw, model.RATIO)
    raw["phone_open_rate"] = derived_signals(root, model, raw)["phone_open_rate"].to_numpy()
    dialog, _ = dialog_features(root, model, raw)
    for field in DIALOG:
        raw[field] = dialog[field].to_numpy()
    drop, add = feature_sets(model)["cross_chat_drop_and_depth_state"]
    features = [c for c in model.OPTIMIZED
                if c not in (*drop, "category", "seller_type", "views_total", "phone_views_total")]
    features += [*add, "phone_open_rate", *DIALOG]
    assert len(features) == 16

    gold = raw.loc[raw.is_deal.notna()].reset_index(drop=True)
    weak = raw.loc[raw.is_deal.isna() & raw.weak_label.notna()].reset_index(drop=True)
    assert len(gold) == 300 and len(weak) == 5827
    assert not np.intersect1d(gold.listing_id, weak.listing_id).size
    old_fields = [c for c in features if c not in (*add, "phone_open_rate", *DIALOG)]
    old, old_table = model.load_validation(bundle / "deals/validation.parquet", old_fields)
    np.testing.assert_array_equal(gold.listing_id, old.listing_id)
    np.testing.assert_array_equal(gold.is_deal.astype(int), old.is_deal)
    pd.testing.assert_frame_equal(
        gold[old_fields], old_table[old_fields], check_dtype=False
    )
    return (gold, weak, features, label_audit, raw) if full_catalog else (gold, weak, features, label_audit)


class FoldModels:
    def __init__(self, model, gold, weak, features):
        self.model = model
        self.gold_all = gold[features]
        self.gold_no_survey = self.gold_all.drop(columns="answer")
        self.weak_table = weak[self.gold_no_survey.columns]
        self.weak_truth = weak.weak_label.to_numpy(dtype=int)
        self.gold_truth = gold.is_deal.to_numpy(dtype=int)
        self.gold_sellers = gold.seller_id.to_numpy()
        self.weak_sellers = weak.seller_id.to_numpy()
        self.weak_dates = weak.closed_at.to_numpy()
        self.weak_not_other = weak.answer.ne(OTHER).to_numpy()
        self.pool_sizes = {"grouped": [], "temporal": []}

    def mixed(self, train, test, weak, variants):
        data = pd.concat([self.gold_no_survey.iloc[train], self.weak_table.iloc[weak]], ignore_index=True)
        truth = np.concatenate([self.gold_truth[train], self.weak_truth[weak]])
        pipeline = self.model.build_model(data.columns)
        transform, estimator = pipeline[:-1], pipeline.steps[-1][1]
        transform.fit(self.gold_no_survey.iloc[train], self.gold_truth[train])
        train_encoded = transform.transform(data)
        test_encoded = transform.transform(self.gold_no_survey.iloc[test])
        for name, ratio in variants.items():
            weights = np.concatenate([np.ones(len(train)), np.full(len(weak), ratio * len(train) / len(weak))])
            fitted = clone(estimator).fit(train_encoded, truth, sample_weight=weights / (1 + ratio))
            yield name, fitted.predict_proba(test_encoded)[:, 1]

    def predict(self, train, test, outer_sellers=(), cutoff=None):
        held_sellers = np.concatenate([np.asarray(outer_sellers, dtype=np.int64), self.gold_sellers[test]])
        assert not np.intersect1d(self.gold_sellers[train], held_sellers).size
        allowed = ~np.isin(self.weak_sellers, held_sellers)
        if cutoff is not None:
            allowed &= self.weak_dates < cutoff
        weak = np.flatnonzero(allowed)
        conservative = np.flatnonzero(allowed & self.weak_not_other)
        self.pool_sizes["grouped" if cutoff is None else "temporal"].append(len(weak))
        gold_truth = self.gold_truth[train]

        def gold_model(data):
            fitted = self.model.build_model(data.columns).fit(data.iloc[train], gold_truth)
            return fitted.predict_proba(data.iloc[test])[:, 1]

        predictions = {
            GOLD: gold_model(self.gold_all),
            GOLD_NO_SURVEY: gold_model(self.gold_no_survey),
        }
        predictions.update(self.mixed(train, test, weak, RATIOS))
        predictions.update(self.mixed(train, test, conservative, {"weak_50_no_other": .50}))

        teacher = self.model.build_model(self.weak_table.columns).fit(self.weak_table.iloc[weak], self.weak_truth[weak])
        score = teacher.decision_function(self.gold_no_survey)
        predictions["weak_prior"] = gold_model(self.gold_all.assign(weak_model_log_odds=score))
        predictions["weak_prior_no_survey"] = gold_model(self.gold_no_survey.assign(weak_model_log_odds=score))
        return predictions


def grouped(ids, truth, groups, n_splits, seed):
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(ids, truth[ids], groups[ids]):
        yield ids[train], ids[test]


def evaluate_fold(model, models, y, groups, masks, train, test, seed, cutoff):
    inner = {name: np.empty(len(y)) for name in VARIANTS}
    for fit, val in grouped(train, y, groups, 3, seed):
        for name, p in models.predict(fit, val, groups[test], cutoff).items():
            inner[name][val] = p
    outer = models.predict(train, test, cutoff=cutoff)
    thresholds = np.asarray(model.THRESHOLDS)
    answer = {}
    for name, probability in outer.items():
        trials = inner[name][train] >= thresholds[:, None]
        threshold = thresholds[model.metrics(y[train], trials, masks[:, train])[:, 2].argmax()]
        answer[name] = probability, probability >= threshold
    return answer


def metrics(model, y, masks, probability, prediction):
    f1, mae, score = model.metrics(y, prediction, masks)[0]
    return {"f1": float(f1), "cat_share_mae": float(mae), "score": float(score),
            "roc_auc": float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else None}


def run(root, model, bundle):
    gold, weak, features, audit = read_training(root, bundle, model)
    model.CATEGORIES += ("chat_depth_state",)
    models = FoldModels(model, gold, weak, features)
    y, groups, dates = models.gold_truth, models.gold_sellers, gold.closed_at.to_numpy()
    masks = np.vstack([gold.category.eq(c) for c in sorted(gold.category.dropna().unique())]).astype(int)
    results = {n: {"by_seed": [], "temporal": {}} for n in VARIANTS}
    has_survey = gold.answer.ne("Нет данных").to_numpy()

    def scores(ids, p, pred):
        summary = metrics(model, y[ids], masks[:, ids], p, pred)
        for name, keep in (("with_survey", has_survey[ids]), ("without_survey", ~has_survey[ids])):
            subset = ids[keep]
            summary[name] = {"n": int(keep.sum()), **metrics(model, y[subset], masks[:, subset], p[keep], pred[keep])}
        return summary

    def predictions(n):
        return {name: (np.empty(n), np.empty(n, dtype=bool)) for name in VARIANTS}

    for seed in range(42, 62):
        accum = predictions(len(gold))
        for train, test in grouped(np.arange(len(gold)), y, groups, 5, seed):
            fitted = evaluate_fold(model, models, y, groups, masks, train, test, seed, None)
            for name, (p, pred) in fitted.items():
                accum[name][0][test], accum[name][1][test] = p, pred
        for name, (p, pred) in accum.items():
            results[name]["by_seed"].append({"seed": seed, **scores(np.arange(len(gold)), p, pred)})
        print("seed", seed, "done", flush=True)
    cv_baseline = np.mean([v["score"] for v in results[GOLD]["by_seed"]])
    assert abs(cv_baseline - 25.58503) < .00001

    late = np.flatnonzero(dates >= np.sort(dates)[150])
    for size in (25, 30, 50, 75, 150):
        blocks = list(windows(dates, groups, size, late))
        np.testing.assert_array_equal(np.sort(np.concatenate([slots for _, _, slots in blocks])),
                                      np.arange(len(late)))
        accum = predictions(len(late))
        for train, test, slots in blocks:
            fitted = evaluate_fold(model, models, y, groups, masks, train, test, 42, dates[test].min())
            for name, (p, pred) in fitted.items():
                accum[name][0][slots], accum[name][1][slots] = p, pred
        for name, (p, pred) in accum.items():
            value = scores(late, p, pred)
            if size == 50:
                last = blocks[-1][2]
                value["last_50"] = metrics(model, y[late[last]], masks[:, late[last]], p[last], pred[last])
            results[name]["temporal"][f"{len(blocks)}x{size}"] = value
        print("temporal", size, "done", flush=True)
    assert abs(results[GOLD]["temporal"]["3x50"]["score"] - 18.712685) < .00001
    return {
        "gold_count": len(gold), "weak_count": len(weak),
        "gold_features": features, "weak_features": models.gold_no_survey.columns.tolist(),
        "survey_check": audit,
        "weak_by_answer": {k: int(v) for k, v in weak.answer.value_counts().items()},
        "weak_pool_size_range": {k: [min(v), max(v)] for k, v in models.pool_sizes.items()},
        "variants": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            for name in ("run_model.py", "deals/validation.parquet", "deals/features.parquet"):
                archive.extract(f"avito_team_bundle/{name}", temporary)
        bundle = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(bundle))
        import run_model as model

        results = run(args.root, model, bundle)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
