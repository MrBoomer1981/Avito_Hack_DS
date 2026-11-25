"""Compare the same 150 late listings across several forward validation schedules."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

from check_features import pattern, timeline
from optimize_avito import derived_signals, feature_sets


SCHEDULES = (25, 30, 50, 75, 150)
VARIANTS = {
    "base_23": "base",
    "candidate_18": "cross_chat_drop_rate_for_both",
    "compact_16": "cross_chat_drop_and_depth_state",
}
PRIMARY_WINDOW = 30
LATE_START = 150


def check_labels(root, model, labels):
    paths = (
        root / "data/verified.csv",
        root / model.PROJECT_DATA.parent / "verified.csv",
        root / "Avito_Hack_DS/DS/data_and_info/data/verified.csv",
    )
    expected = pl.DataFrame({"listing_id": labels.listing_id.to_numpy(), "is_deal": labels.is_deal.to_numpy()})
    for path in paths:
        raw = pl.read_csv(path, schema_overrides={"listing_id": pl.Int64, "is_deal": pl.Int64})
        actual = raw.select("listing_id", "is_deal").sort("listing_id")
        if not actual.equals(expected):
            raise ValueError(f"Unexpected set of verified listings in {path}")


def windows(dates, sellers, size, test_ids):
    ordered = np.sort(dates)
    for start in range(LATE_START, len(dates), size):
        stop = min(start + size, len(dates))
        boundary = ordered[start]
        mask = dates >= boundary
        if stop < len(dates):
            mask &= dates < ordered[stop]
        test = np.flatnonzero(mask)
        train = np.flatnonzero((dates < boundary) & ~np.isin(sellers, sellers[test]))
        slots = np.searchsorted(test_ids, test)
        assert len(test) > 0 and np.array_equal(test_ids[slots], test)
        assert dates[train].max() < dates[test].min()
        assert not np.intersect1d(sellers[train], sellers[test]).size
        yield train, test, slots


def predict(model, table, truth, sellers, masks, train, test):
    inner = np.empty(len(train))
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for fit, val in splitter.split(train, truth[train], sellers[train]):
        learner = model.build_model(table.columns).fit(table.iloc[train[fit]], truth[train[fit]])
        inner[val] = learner.predict_proba(table.iloc[train[val]])[:, 1]
    grid = np.asarray(model.THRESHOLDS)
    scores = model.metrics(truth[train], inner >= grid[:, None], masks[:, train])[:, 2]
    threshold = float(grid[scores.argmax()])
    learner = model.build_model(table.columns).fit(table.iloc[train], truth[train])
    probability = learner.predict_proba(table.iloc[test])[:, 1]
    return probability, threshold


def summarize(model, truth, masks, predictions):
    f1, mae, score = model.metrics(truth, predictions, masks)[0]
    return dict(f1=f1, cat_share_mae=mae, score=score)


def paired_bootstrap(truth, masks, seller_ids, predictions):
    """Resample sellers on existing paired predictions, keeping trained models fixed."""
    groups, mapping = np.unique(seller_ids, return_inverse=True)
    rng = np.random.default_rng(42)
    resamples = rng.integers(0, len(groups), size=(4000, len(groups)))
    group_weights = np.vstack([np.bincount(row, minlength=len(groups)) for row in resamples])
    weights = group_weights[:, mapping]
    total_by_category = weights @ masks.T

    def scores(prediction):
        total_predicted = weights @ prediction
        tp = weights @ (truth * prediction)
        f1 = 2 * tp / (weights @ truth + total_predicted)
        delta = (weights * (prediction - truth)) @ masks.T
        mae = np.divide(
            np.abs(delta), total_by_category, out=np.zeros_like(delta, dtype=float),
            where=total_by_category != 0,
        ).sum(axis=1) / (total_by_category > 0).sum(axis=1)
        return 20 * np.clip((f1 - .60) / .25, 0, 1) + 10 * np.clip((.15 - mae) / .14, 0, 1)

    candidate = scores(predictions["candidate_18"].astype(int))
    intervals = {}
    for other in ("base_23", "compact_16"):
        delta = candidate - scores(predictions[other].astype(int))
        intervals[other] = {
            "conditional_95_interval": np.quantile(delta, [.025, .975]).tolist(),
            "positive_fraction": float(np.mean(delta > 0)),
        }
    return {"seller_groups": len(groups), "repetitions": len(weights), "candidate_minus": intervals}


def evaluate(root, model, validation):
    fields = tuple(name for name in model.OPTIMIZED if name != "category")
    labels, base = model.load_validation(validation, fields)
    check_labels(root, model, labels)
    dates = timeline(root, model, labels)
    truth, sellers = labels.is_deal.to_numpy(), labels.seller_id.to_numpy()
    categories = sorted(labels.category.dropna().unique())
    masks = np.vstack([labels.category.eq(category) for category in categories]).astype(int)
    test_ids = np.flatnonzero(dates >= np.sort(dates)[LATE_START])
    assert len(test_ids) == 150
    late_truth, late_masks = truth[test_ids], masks[:, test_ids]

    data = base.copy()
    data["phone_open_rate"] = derived_signals(root, model, labels)["phone_open_rate"].to_numpy()
    data["chat_depth_state"] = pattern(data, model.RATIO)
    model.CATEGORIES += ("chat_depth_state",)
    definitions = feature_sets(model)
    tables = {}
    for name, key in VARIANTS.items():
        drop, add = definitions[key]
        tables[name] = data[[c for c in fields if c not in drop] + list(add)]

    results = {"features": {name: table.columns.tolist() for name, table in tables.items()},
               "schemes": {}, "verified_label_count": len(labels)}
    reference = {"base_23": 15.036293840, "candidate_18": 15.850770741, "compact_16": 14.726661}
    for size in SCHEDULES:
        blocks = list(windows(dates, sellers, size, test_ids))
        np.testing.assert_array_equal(np.sort(np.concatenate([slots for _, _, slots in blocks])),
                                      np.arange(len(test_ids)))
        scheme = {"blocks": [{"n_train": len(train), "n_test": len(test)}
                             for train, test, _ in blocks], "models": {}}
        paired = {}
        for name, table in tables.items():
            probabilities = np.empty(len(test_ids))
            thresholds = np.empty(len(test_ids))
            for train, test, slots in blocks:
                probabilities[slots], thresholds[slots] = predict(model, table, truth, sellers, masks, train, test)
            tuned = probabilities >= thresholds
            paired[name] = tuned
            scheme["models"][name] = {
                "tuned": summarize(model, late_truth, late_masks, tuned),
                "fixed_050": summarize(model, late_truth, late_masks, probabilities >= .50),
                "shrink_to_050": summarize(model, late_truth, late_masks,
                                           probabilities >= (thresholds + .50) / 2),
                "thresholds": [float(thresholds[slots[0]]) for _, _, slots in blocks],
                "block_details": [
                    {
                        **summarize(model, late_truth[slots], late_masks[:, slots], tuned[slots]),
                        "first_close": str(dates[test].min()),
                        "last_close": str(dates[test].max()),
                    }
                    for _, test, slots in blocks
                ],
            }
            if size == 50:
                assert abs(scheme["models"][name]["tuned"]["score"] - reference[name]) < 2e-5
        if size == PRIMARY_WINDOW:
            scheme["paired_bootstrap_tuned"] = paired_bootstrap(late_truth, late_masks, sellers[test_ids], paired)
        results["schemes"][str(size)] = scheme
        print(size, scheme["blocks"], {
            name: [round(metrics[rule]["score"], 4) for rule in ("tuned", "fixed_050", "shrink_to_050")]
            for name, metrics in scheme["models"].items()
        }, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            archive.extract("avito_team_bundle/run_model.py", temporary)
            archive.extract("avito_team_bundle/deals/validation.parquet", temporary)
        bundle = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(bundle))
        import run_model as model

        results = evaluate(args.root, model, bundle / "deals/validation.parquet")
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
