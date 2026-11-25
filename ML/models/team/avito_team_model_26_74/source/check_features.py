"""Evaluate the shipped Avito feature set and candidate replacements."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold


def pattern(table, columns):
    flags = table.loc[:, list(columns)]
    if not flags.isin([0, 1]).all().all():
        raise ValueError("Composite states require binary source features.")
    return flags.astype(int).astype(str).agg("".join, axis=1)


def candidates(table, model):
    data = table.copy()
    seller_reply = model.SELLER_SEQUENCES[:4]
    seller_details = seller_reply[1:]
    for name, columns in (
        ("messages_per_chat_state", model.RATIO),
        ("seller_after_arrival_state", seller_reply),
        ("seller_reply_details_state", seller_details),
        ("buyer_journey_state", model.BUYER_FLAGS),
    ):
        data[name] = pattern(data, columns)
        model.CATEGORIES += (name,)

    chats, messages = data.chats_total, data.messages_total
    data["messages_per_chat_continuous"] = np.log1p(messages / chats.where(chats > 0)).fillna(-1)
    data["chat_activity_log"] = (np.log1p(chats) + np.log1p(messages)) / 2
    data["seller_concrete_reply"] = data.loc[:, list(seller_details)].any(axis=1).astype(int)

    versions = {"baseline": ((), ())}
    versions.update({f"drop:{feature}": ((feature,), ()) for feature in table.columns})
    versions.update({
        "drop_hour_pair": (model.HOUR, ()),
        "drop_chat_depth_buckets": (model.RATIO, ()),
        "drop_cross_chat_seller_flags": (seller_reply, ()),
        "drop_all_seller_sequences": (model.SELLER_SEQUENCES, ()),
        "drop_buyer_flags": (model.BUYER_FLAGS, ()),
        "joint_seller_type_only": (("seller_type", "close_type"), ()),
        "depth_as_state": (model.RATIO, ("messages_per_chat_state",)),
        "depth_as_number": (model.RATIO, ("messages_per_chat_continuous",)),
        "seller_reply_as_state": (seller_reply, ("seller_after_arrival_state",)),
        "seller_details_as_state": (seller_details, ("seller_reply_details_state",)),
        "seller_concrete_reply": (seller_reply, ("seller_concrete_reply",)),
        "buyer_journey_as_state": (model.BUYER_FLAGS, ("buyer_journey_state",)),
        "activity_as_one_number": (("chats_total", "messages_total"), ("chat_activity_log",)),
        "depth_state_without_generic_reply": (
            (*model.RATIO, seller_reply[0]), ("messages_per_chat_state",)
        ),
        "drop_category_and_messages": (("category", "messages_total"), ()),
        "activity_as_one_number_without_category": (
            ("category", "chats_total", "messages_total"), ("chat_activity_log",)
        ),
    })
    for name, (drop, add) in versions.items():
        fields = [col for col in table.columns if col not in drop] + list(add)
        yield name, data[fields], drop, add


def timeline(root, model, labels):
    listings = pl.read_parquet(
        root / model.PROJECT_DATA / "listings.parquet", columns=["listing_id", "closed_at"]
    ).with_columns(pl.col("listing_id").cast(pl.Int64), pl.col("closed_at").str.to_datetime())
    used = listings.filter(pl.col("listing_id").is_in(labels.listing_id.tolist())).sort("listing_id")
    np.testing.assert_array_equal(used["listing_id"].to_numpy(), labels.listing_id)
    dates = used["closed_at"].to_numpy()
    if len(dates) != 300 or np.isnat(dates).any():
        raise ValueError("The temporal protocol requires 300 verified listings with closing dates.")
    return dates


def temporal_folds(dates, groups):
    ordered = np.sort(dates)
    for start, stop in ((150, 200), (200, 250), (250, 300), (180, 300), (225, 300)):
        test = dates >= ordered[start]
        if stop < len(dates):
            test &= dates < ordered[stop]
        test = np.flatnonzero(test)
        train = np.flatnonzero((dates < ordered[start]) & ~np.isin(groups, groups[test]))
        assert len(test) == stop - start and dates[train].max() < dates[test].min()
        assert not np.intersect1d(groups[train], groups[test]).size
        yield start, stop, train, test


def temporal_eval(model, table, truth, groups, dates, masks, folds):
    def metrics(test, prediction):
        f1, mae, score = model.metrics(truth[test], prediction, masks[:, test])[0]
        return {"f1": f1, "cat_share_mae": mae, "score": score, "n_test": len(test)}

    blocks, tests, predictions = {}, [], []
    thresholds = np.asarray(model.THRESHOLDS)
    for start, stop, train, test in folds:
        inner = np.empty(len(train))
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        for fit, val in splitter.split(train, truth[train], groups[train]):
            estimator = model.build_model(table.columns).fit(table.iloc[train[fit]], truth[train[fit]])
            inner[val] = estimator.predict_proba(table.iloc[train[val]])[:, 1]
        scores = model.metrics(truth[train], inner >= thresholds[:, None], masks[:, train])
        threshold = thresholds[scores[:, 2].argmax()]
        estimator = model.build_model(table.columns).fit(table.iloc[train], truth[train])
        prediction = estimator.predict_proba(table.iloc[test])[:, 1] >= threshold
        blocks[f"late_{stop - start}" if stop == 300 and start in (180, 225) else f"{start}:{stop}"] = {
            **metrics(test, prediction), "n_train": len(train), "threshold": threshold,
            "first_date": str(pd.Timestamp(dates[test].min()).date()),
            "last_date": str(pd.Timestamp(dates[test].max()).date()),
        }
        if start in (150, 200, 250):
            tests.append(test)
            predictions.append(prediction)
    blocks["pooled_150"] = metrics(np.concatenate(tests), np.concatenate(predictions))
    return blocks


def run(root, model, validation, output, only):
    labels, table = model.load_validation(validation, model.TEAM)
    dates = timeline(root, model, labels)
    truth, groups = labels.is_deal.to_numpy(), labels.seller_id.to_numpy()
    categories = sorted(labels.category.dropna().unique())
    masks = np.vstack([labels.category.eq(c) for c in categories]).astype(int)
    folds = list(temporal_folds(dates, groups))
    seeds = list(range(42, 62))
    support = {
        key: {"n_unique": int(table[key].nunique()), "n_nonzero": int(table[key].gt(0).sum())}
        for key in [*model.RATIO, *model.SELLER_SEQUENCES, *model.BUYER_FLAGS]
    }
    assert (table.loc[:, list(model.RATIO)].sum(axis=1) == 1).all()
    results = {
        "seeds": seeds,
        "support": support,
        "chats_messages_spearman": table.chats_total.corr(table.messages_total, method="spearman"),
        "versions": {},
    }
    for name, features, drop, add in candidates(table, model):
        if only and name != "baseline" and name not in only:
            continue
        group_scores = np.asarray([model.evaluate(labels, features, seed) for seed in seeds])
        by_time = temporal_eval(model, features, truth, groups, dates, masks, folds)
        if name == "baseline":
            assert abs(group_scores[:, 2].mean() - 23.7354848562) < 1e-8
            assert abs(by_time["pooled_150"]["score"] - 12.7328882597) < 1e-8
        results["versions"][name] = {
            "columns": features.columns.tolist(), "dropped": drop, "added": add,
            "by_seed": [
                {"seed": seed, "f1": f1, "cat_share_mae": mae, "score": score, "roc_auc": auc}
                for seed, (f1, mae, score, auc) in zip(seeds, group_scores)
            ],
            "by_time": by_time,
        }
        print(name, round(group_scores[:, 2].mean(), 4), round(by_time["pooled_150"]["score"], 4), flush=True)
    if only and (unknown := set(only) - results["versions"].keys()):
        raise ValueError(f"Unknown experiment names: {sorted(unknown)}")
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="Run selected experiment names alongside the baseline")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            archive.extract("avito_team_bundle/run_model.py", temporary)
            archive.extract("avito_team_bundle/deals/validation.parquet", temporary)
        folder = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(folder))
        import run_model as model

        run(args.root, model, folder / "deals/validation.parquet", args.output, args.only)


if __name__ == "__main__":
    main()
