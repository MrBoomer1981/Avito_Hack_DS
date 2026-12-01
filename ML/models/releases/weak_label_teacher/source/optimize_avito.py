"""Compare compact deal-prediction feature sets without listing category."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from check_features import pattern, temporal_eval, temporal_folds, timeline


def derived_signals(root, model, labels):
    source = root / model.PROJECT_DATA
    listings = pl.read_parquet(
        source / "listings.parquet",
        columns=["listing_id", "published_at", "closed_at", "views_total"],
    ).filter(pl.col("listing_id").cast(pl.Int64).is_in(labels.listing_id.to_list())).with_columns(
        pl.col("published_at", "closed_at").str.to_datetime()
    )
    activity = pl.read_csv(
        source.parent / "events.csv",
        columns=["listing_id", "event_time", "event_type", "user_id"],
        schema_overrides={"listing_id": pl.String, "user_id": pl.String},
    ).filter(pl.col("event_type").is_in(["phone_view", "chat_start"])).with_columns(
        pl.col("event_time").str.to_datetime()
    ).join(listings, on="listing_id", validate="m:1").filter(
        pl.col("event_time").is_between(pl.col("published_at"), pl.col("closed_at"))
    ).unique(subset=["listing_id", "user_id", "event_type", "event_time"])
    opens = activity.filter(pl.col("event_type") == "phone_view").group_by("listing_id").agg(
        pl.len().alias("phone_opens"), pl.col("event_time").max().alias("last_phone_open"),
        pl.col("user_id").drop_nulls().n_unique().alias("phone_users"),
    )
    contacts = activity.group_by("listing_id").agg(
        pl.col("user_id").drop_nulls().n_unique().alias("contact_users")
    )
    data = listings.join(opens, on="listing_id", how="left", validate="1:1").join(
        contacts, on="listing_id", how="left", validate="1:1"
    ).with_columns(pl.col("listing_id").cast(pl.Int64)).sort("listing_id")
    np.testing.assert_array_equal(data["listing_id"].to_numpy(), labels.listing_id)

    def per_hundred(column):
        return pl.when(pl.col("views_total") > 0).then(
            (100 * pl.col(column).fill_null(0) / pl.col("views_total")).log1p()
        )

    return data.select(
        per_hundred("phone_opens").alias("phone_open_rate"),
        (-(pl.col("closed_at") - pl.col("last_phone_open")).dt.total_seconds() / 86400)
        .exp().fill_null(0).alias("phone_close_recency"),
        pl.col("phone_users").fill_null(0).log1p().alias("phone_users_log"),
        pl.col("contact_users").fill_null(0).log1p().alias("contact_users_log"),
        per_hundred("contact_users").alias("contact_rate"),
        ((pl.col("closed_at") - pl.col("published_at")).dt.total_seconds() / 3600)
        .log1p().alias("lifetime_log_hours"),
    )


def feature_sets(model):
    cross_chat = model.SELLER_SEQUENCES[:4]
    return {
        "base": ((), ()),
        "no_phone": (("phone_views_total",), ()),
        "no_generic_reply": (("arrival_then_other_reply",), ()),
        "no_buyer_arrival": (("buyer_arrival",), ()),
        "no_sold_then_available": (("sold_then_available",), ()),
        "no_messages": (("messages_total",), ()),
        "no_views": (("views_total",), ()),
        "no_seller_type": (("seller_type",), ()),
        "seller_status_joint": (("seller_type", "close_type"), ()),
        "no_cross_chat_seller_flags": (cross_chat, ()),
        "depth_categorical_no_reply": (
            (*model.RATIO, "arrival_then_other_reply"), ("chat_depth_state",)
        ),
        "phone_rate_instead_of_count": (("phone_views_total",), ("phone_open_rate",)),
        "phone_rate_instead_of_views": (("views_total",), ("phone_open_rate",)),
        "phone_rate_instead_of_both": (("phone_views_total", "views_total"), ("phone_open_rate",)),
        "phone_recency_instead_of_count": (("phone_views_total",), ("phone_close_recency",)),
        "phone_recency_instead_of_views": (("views_total",), ("phone_close_recency",)),
        "phone_recency_instead_of_reply": (("arrival_then_other_reply",), ("phone_close_recency",)),
        "unique_phone_users": (("phone_views_total",), ("phone_users_log",)),
        "combined_contact_users": (("phone_views_total", "chats_total"), ("contact_users_log",)),
        "combined_contact_rate": (("phone_views_total", "chats_total", "views_total"), ("contact_rate",)),
        "survey_by_status": (("answer",), ("answer_close_type",)),
        "lifetime_instead_of_views": (("views_total",), ("lifetime_log_hours",)),
        "compact_rate": (
            (*model.RATIO, "arrival_then_other_reply", "phone_views_total"),
            ("chat_depth_state", "phone_open_rate"),
        ),
        "compact_recency": (
            (*model.RATIO, "arrival_then_other_reply", "phone_views_total"),
            ("chat_depth_state", "phone_close_recency"),
        ),
        "no_cross_chat_or_messages": ((*cross_chat, "messages_total"), ()),
        "cross_chat_drop_and_depth_state": ((*cross_chat, *model.RATIO), ("chat_depth_state",)),
        "cross_chat_drop_rate_for_count": ((*cross_chat, "phone_views_total"), ("phone_open_rate",)),
        "cross_chat_drop_rate_for_views": ((*cross_chat, "views_total"), ("phone_open_rate",)),
        "cross_chat_drop_rate_for_both": (
            (*cross_chat, "phone_views_total", "views_total"), ("phone_open_rate",)
        ),
    }


def evaluate(root, model, validation, selected):
    labels, base = model.load_validation(validation, tuple(c for c in model.OPTIMIZED if c != "category"))
    dates = timeline(root, model, labels)
    truth, groups = labels.is_deal.to_numpy(), labels.seller_id.to_numpy()
    categories = sorted(labels.category.dropna().unique())
    masks = np.vstack([labels.category.eq(c) for c in categories]).astype(int)
    folds = list(temporal_folds(dates, groups))
    data = base.copy()
    for series in derived_signals(root, model, labels).iter_columns():
        data[series.name] = series.to_numpy()
    data["chat_depth_state"] = pattern(data, model.RATIO)
    data["answer_close_type"] = data["answer"] + " | " + data["close_type"]
    model.CATEGORIES += ("chat_depth_state", "answer_close_type")

    definitions = feature_sets(model)
    if selected and (unknown := set(selected) - definitions.keys()):
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    results = {}
    for name, (drop, add) in definitions.items():
        if selected and name != "base" and name not in selected:
            continue
        features = data[[col for col in base if col not in drop] + list(add)]
        by_seed = [
            dict(zip(("f1", "cat_share_mae", "score", "roc_auc"), model.evaluate(labels, features, seed)),
                 seed=seed)
            for seed in range(42, 62)
        ]
        by_time = temporal_eval(model, features, truth, groups, dates, masks, folds)
        cv = float(np.mean([row["score"] for row in by_seed]))
        time = float(by_time["pooled_150"]["score"])
        if name == "base":
            assert abs(cv - 24.377063) < 1e-6 and abs(time - 15.036294) < 1e-6
        results[name] = {
            "features": features.columns.tolist(), "dropped": drop, "added": add,
            "by_seed": by_seed, "by_time": by_time,
        }
        print(name, features.shape[1], f"{cv:.5f}", f"{time:.5f}",
              f"{by_time['late_120']['score']:.5f}", f"{by_time['late_75']['score']:.5f}",
              f"{by_time['250:300']['score']:.5f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            archive.extract("avito_team_bundle/run_model.py", temporary)
            archive.extract("avito_team_bundle/deals/validation.parquet", temporary)
        bundle = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(bundle))
        import run_model as model

        results = evaluate(args.root, model, bundle / "deals/validation.parquet", args.only)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
