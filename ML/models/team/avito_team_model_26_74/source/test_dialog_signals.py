"""Test role-aware chat endings, seller response time and the closing gap."""

import argparse
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from check_features import pattern, temporal_eval, temporal_folds, timeline
from compare_forward import predict, summarize, windows
from optimize_avito import derived_signals, feature_sets


KEY = ["listing_id", "chat_number"]
FAMILY = {"14": "cross_chat_drop_and_depth_state", "17": "no_cross_chat_seller_flags"}
ENDING = ("tail_progress_share", "tail_refusal_share", "tail_seller_unavailable_share",
          "tail_unanswered_question_share")
RESPONSE = ("median_first_seller_reply_log_min", "first_reply_within_1h_share", "no_seller_reply_share")
CLOSING_GAP = "last_message_to_close_log_hours"
FEATURES = (*ENDING, *RESPONSE, CLOSING_GAP)


def compact_templates(templates):
    return [re.sub("[^а-яa-z]", "", x.lower().replace("ё", "е")) for x in templates]


def preclose_messages(source, listings):
    raw = pl.read_parquet(
        source / "messages.parquet",
        columns=[*KEY, "message_number", "author", "text", "sent_at", "listing_period"],
    )
    return (
        raw.filter(pl.col("listing_period").is_null())
        .join(listings.select("listing_id", "published_at", "closed_at"), on="listing_id", validate="m:1")
        .with_columns(pl.col("sent_at").str.to_datetime())
        .filter(pl.col("sent_at").is_between("published_at", "closed_at") & pl.col("author").is_in(["buyer", "seller"]))
        .sort([*KEY, "sent_at", "message_number"])
        .unique(subset=[*KEY, "sent_at", "author", "text"], keep="first", maintain_order=True)
        .with_row_index("position")
        .with_columns(
            pl.col("text").fill_null("").str.normalize("NFKC").str.to_lowercase()
            .str.replace_all("ё", "е").str.replace_all("[^а-яa-z]", "").alias("phrase"),
            pl.col("position").filter(pl.col("author") == "buyer").min().over(KEY).alias("first_buyer_position"),
        )
    )


def chat_signals(messages, model):
    buyer = pl.col("author") == "buyer"
    seller = pl.col("author") == "seller"
    progress = compact_templates(model.ARRIVAL | model.THANKS | {"подъехал, у подъезда"})
    refusal = compact_templates(model.CANCEL | {"уже купил в другом месте", "дорого, спасибо"})
    unavailable = compact_templates(
        {"уже продано", "извините, уже продано", "уже забрали", "извините, уже забрали", "товар уже продан"}
    )
    return (
        messages.group_by(KEY).agg(
            pl.col("sent_at").filter(buyer).first().alias("first_buyer_at"),
            pl.col("sent_at").filter(seller & (pl.col("position") > pl.col("first_buyer_position")))
            .first().alias("first_seller_reply_at"),
            pl.col("sent_at").last().alias("chat_last_message_at"),
            pl.col("closed_at").first(),
            (buyer & pl.col("phrase").is_in(progress)).tail(3).any().alias("tail_progress"),
            (buyer & pl.col("phrase").is_in(refusal)).tail(3).any().alias("tail_refusal"),
            (seller & pl.col("phrase").is_in(unavailable)).tail(3).any().alias("tail_seller_unavailable"),
            (buyer & pl.col("text").fill_null("").str.contains("?", literal=True))
            .last().alias("tail_unanswered_question"),
        ).filter(pl.col("first_buyer_at").is_not_null())
        .with_columns(
            ((pl.col("first_seller_reply_at") - pl.col("first_buyer_at")).dt.total_seconds()/60)
            .alias("first_reply_minutes"),
            ((pl.col("closed_at") - pl.col("first_buyer_at")).dt.total_seconds()/60).alias("observed_minutes"),
        ).with_columns(
            (pl.col("first_reply_minutes") <= 60).fill_null(False).alias("reply_in_hour"),
        )
    )


def dialog_features(root, model, labels):
    source = root / model.PROJECT_DATA
    listings = pl.read_parquet(
        source / "listings.parquet", columns=["listing_id", "published_at", "closed_at", "dates_swapped"]
    ).filter(pl.col("listing_id").cast(pl.Int64).is_in(labels.listing_id.tolist())).with_columns(
        pl.col("published_at", "closed_at").str.to_datetime()
    )
    ids = listings.select(pl.col("listing_id").cast(pl.Int64)).sort("listing_id")
    np.testing.assert_array_equal(ids["listing_id"].to_numpy(), labels.listing_id)
    messages = preclose_messages(source, listings.filter(pl.col("dates_swapped").ne(1)))
    chats = chat_signals(messages, model)
    assert chats.filter(pl.col("first_reply_minutes") < 0).is_empty()
    has_hour_outcome = pl.col("reply_in_hour") | (pl.col("observed_minutes") >= 60)
    summaries = chats.group_by("listing_id").agg(
        *(pl.col(c).mean().alias(c + "_share") for c in
          ("tail_progress", "tail_refusal", "tail_seller_unavailable", "tail_unanswered_question")),
        pl.col("first_reply_minutes").median().log1p().alias("median_first_seller_reply_log_min"),
        pl.col("reply_in_hour").filter(has_hour_outcome).mean().alias("first_reply_within_1h_share"),
        pl.col("first_seller_reply_at").is_null().mean().alias("no_seller_reply_share"),
        ((pl.col("closed_at").first() - pl.col("chat_last_message_at").max()).dt.total_seconds()/3600)
        .log1p().alias(CLOSING_GAP),
    ).with_columns(pl.col("listing_id").cast(pl.Int64))
    data = ids.join(summaries, on="listing_id", how="left", validate="1:1", maintain_order="left")
    return data.select(FEATURES), {"included_messages": messages.height, "eligible_buyer_chats": chats.height}


def candidates():
    return {
        "base": ((), ()),
        "endings": ((), ENDING),
        "responses": ((), RESPONSE),
        "closing_gap": ((), (CLOSING_GAP,)),
        "endings_and_responses": ((), (*ENDING, *RESPONSE)),
        "all_dialog_signals": ((), FEATURES),
        "responses_and_unanswered_question": ((), (*RESPONSE, "tail_unanswered_question_share")),
        "median_reply_and_question": ((), ("median_first_seller_reply_log_min", "tail_unanswered_question_share")),
        "median_reply_and_no_reply": ((), ("median_first_seller_reply_log_min", "no_seller_reply_share")),
        "buyer_tail_replaces_arrival_and_thanks": (
            ("buyer_arrival", "arrival_then_positive_thanks"), ("tail_progress_share",)
        ),
        **{feature: ((), (feature,)) for feature in (*ENDING, *RESPONSE)},
    }


def run(root, model, bundle, family, selected):
    raw_fields = [c for c in model.OPTIMIZED if c != "category"]
    labels, base = model.load_validation(bundle / "deals/validation.parquet", raw_fields)
    signals, audit = dialog_features(root, model, labels)
    periods = timeline(root, model, labels)
    truth, sellers = labels.is_deal.to_numpy(), labels.seller_id.to_numpy()
    categories = sorted(labels.category.dropna().unique())
    masks = np.vstack([labels.category.eq(c) for c in categories]).astype(int)
    time_folds = list(temporal_folds(periods, sellers))
    late = np.flatnonzero(periods >= np.sort(periods)[150])
    schedules = {n: list(windows(periods, sellers, n, late)) for n in (25, 30, 75, 150)}

    data = base.assign(
        phone_open_rate=derived_signals(root, model, labels)["phone_open_rate"].to_numpy(),
        chat_depth_state=pattern(base, model.RATIO),
    )
    for feature in signals.iter_columns():
        data[feature.name] = feature.to_numpy()
    model.CATEGORIES += ("chat_depth_state",)
    drop, add = feature_sets(model)[FAMILY[family]]
    fields = [c for c in raw_fields if c not in (*drop, "views_total", "phone_views_total", "seller_type")]
    fields += [*add, "phone_open_rate"]
    assert len(fields) == int(family)
    results = {}
    definitions = candidates()
    if selected and (unknown := set(selected) - definitions.keys()):
        raise ValueError(f"Unknown candidates: {sorted(unknown)}")
    for name, (drop, add) in definitions.items():
        if selected and name != "base" and name not in selected:
            continue
        table = data[[c for c in fields if c not in drop] + list(add)]
        grouped = [
            dict(zip(("f1", "cat_share_mae", "score", "roc_auc"), model.evaluate(labels, table, seed)),
                 seed=seed)
            for seed in range(42, 62)
        ]
        temporal = temporal_eval(model, table, truth, sellers, periods, masks, time_folds)
        for size, blocks in schedules.items():
            prediction = np.empty(len(late), dtype=int)
            np.testing.assert_array_equal(np.sort(np.concatenate([slots for _, _, slots in blocks])),
                                          np.arange(len(late)))
            for train, test, slots in blocks:
                probability, threshold = predict(model, table, truth, sellers, masks, train, test)
                prediction[slots] = probability >= threshold
            temporal[f"{len(blocks)}x{size}"] = summarize(model, truth[late], masks[:, late], prediction)
        average = np.mean([v["score"] for v in grouped])
        if name == "base":
            assert abs(average - {"14": 25.300432, "17": 25.310204}[family]) < 1e-6
            assert abs(temporal["pooled_150"]["score"] - 15.412004) < 1e-6
        results[name] = {"columns": table.columns.tolist(), "added": add, "dropped": drop,
                         "by_seed": grouped, "temporal": temporal}
        print(family, name, len(table.columns), round(average, 5), [
            round(temporal[k]["score"], 5) for k in ("6x25", "5x30", "pooled_150", "2x75", "1x150", "250:300")
        ], flush=True)
    return {"audit": audit, "coverage": {c: signals.height - signals[c].null_count() for c in FEATURES},
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--family", choices=FAMILY, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            for name in ("run_model.py", "deals/validation.parquet"):
                archive.extract(f"avito_team_bundle/{name}", temporary)
        bundle = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(bundle))
        import run_model as model

        data = run(args.root, model, bundle, args.family, args.only)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
