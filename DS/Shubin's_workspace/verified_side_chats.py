"""Добавление короткого чата из того же обучающего фолда."""
import argparse
import hashlib
import math
import re
from collections import defaultdict
from statistics import median

import polars as pl

from synthesize_verified import HERE, verified_rows
from verified_tail_questions import FEATURE, KEY, build, implicit_question, preclose_messages

OPENINGS = {"актуально", "привет актуально", "добрый день актуально", "здравствуйте еще актуально",
            "добрый вечер продаете еще", "здравствуйте"}
ANSWERS = {"да", "актуально", "здравствуйте да", "да актуально", "да продаю", "да еще продаю",
           "добрый да", "здравствуйте", "здравствуйте слушаю", "добрый день"}
ENDINGS = {"понял спасибо", "подумаю спасибо"}


def neutral(chat):
    roles = [r["author"] for r in chat]
    phrases = [" ".join(re.findall("[а-я]+", (r["text"] or "").lower().replace("ё", "е")))
               for r in chat]
    return (roles in (["buyer", "seller"], ["buyer", "seller", "buyer"])
            and phrases[0] in OPENINGS and phrases[1] in ANSWERS
            and (len(chat) == 2 or phrases[2] in ENDINGS))


def depth(messages, chats):
    if not chats:
        return "0001"
    return "1000" if messages < 3 * chats else "0100" if messages < 5 * chats else "0010"


def load_chats(gold):
    directory = HERE / "cleaned_data/parquet"
    listings = pl.read_parquet(directory / "listings.parquet").filter(
        pl.col("listing_id").cast(pl.Int64).is_in(gold["listing_id"].to_list())
        & pl.col("dates_swapped").eq(0)
    ).with_columns(pl.col("closed_at", "published_at").str.to_datetime())
    periods = {int(r["listing_id"]): (r["published_at"], r["closed_at"])
               for r in listings.iter_rows(named=True)}
    raw = pl.scan_parquet(directory / "messages.parquet").filter(
        pl.col("listing_id").is_in(listings["listing_id"].to_list())
    ).group_by(KEY).len().collect()
    lengths = {(int(i), n): size for i, n, size in raw.iter_rows()}
    groups = defaultdict(list)
    for r in preclose_messages(directory, listings).iter_rows(named=True):
        groups[int(r["listing_id"]), r["chat_number"]].append(r)
    contexts = defaultdict(lambda: {"replies": [], "questions": 0, "chats": 0})
    donors = []
    for (i, n), chat in sorted(groups.items()):
        ctx = contexts[i]
        first = chat[0]["sent_at"]
        ctx["first"] = min(first, ctx.get("first", first))
        buyer = next((k for k,r in enumerate(chat) if r["author"] == "buyer"), None)
        if buyer is None:
            continue
        ctx["chats"] += 1
        last = chat[-1]
        text = last["text"] or ""
        ctx["questions"] += last["author"] == "buyer" and ("?" in text or implicit_question(text))
        reply = next((r for r in chat[buyer+1:] if r["author"] == "seller"), None)
        if reply:
            ctx["replies"].append((reply["sent_at"] - chat[buyer]["sent_at"]).total_seconds()/60)
        if len(chat) == lengths[i,n] and neutral(chat):
            donors.append((i, n, chat))
    return periods, contexts, donors


def close_value(original, value):
    if original is None or value is None:
        return original is value
    return math.isclose(original, value, abs_tol=1e-9)


def copies(train, data):
    periods, contexts, donors = data
    ids = set(train["listing_id"])
    pool = [d for d in donors if d[0] in ids]
    result = []
    for row in train.iter_rows(named=True):
        i = row["listing_id"]
        row.update(listing_id=-i, source_listing_id=i, donor_listing_id=None,
                   donor_chat_number=None, inserted_at=None)
        result.append(row)
        if i not in periods:
            continue
        start, end = periods[i]
        ctx = contexts[i]
        end = min(end, ctx.get("first", end))
        total, replies = ctx["chats"], ctx["replies"]
        if not (close_value(row[FEATURE], ctx["questions"]/total if total else None)
                and close_value(row["median_first_seller_reply_log_min"],
                                math.log1p(median(replies)) if replies else None)
                and row["chat_depth_state"] == depth(row["messages_total"], row["chats_total"])):
            continue
        options = [d for d in pool if d[0] != i and
                   d[2][-1]["sent_at"] - d[2][0]["sent_at"] < end-start]
        if not options:
            continue
        h = hashlib.sha256(f"side-chat/{i}".encode()).digest()
        source, n, chat = options[int.from_bytes(h[:8], "big") % len(options)]
        duration = chat[-1]["sent_at"] - chat[0]["sent_at"]
        when = start + (end-start-duration)/2
        # Чат заканчивается до исходной переписки и не содержит сигналов продажи или покупки.
        row.update(donor_listing_id=source, donor_chat_number=n, inserted_at=when)
        row["messages_total"] += len(chat)
        row["chats_total"] += 1
        row["chat_depth_state"] = depth(row["messages_total"], row["chats_total"])
        tail = chat[-1]["text"] or ""
        unanswered = chat[-1]["author"] == "buyer" and ("?" in tail or implicit_question(tail))
        row[FEATURE] = (ctx["questions"] + unanswered)/(total+1)
        minutes = (chat[1]["sent_at"] - chat[0]["sent_at"]).total_seconds()/60
        row["median_first_seller_reply_log_min"] = math.log1p(median([*replies, minutes]))
    return pl.DataFrame(result, schema={**train.schema, "source_listing_id": pl.Int64,
        "donor_listing_id": pl.Int64, "donor_chat_number": pl.Int64, "inserted_at": pl.Datetime})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ids", help="CSV с listing_id текущего train-фолда")
    parser.add_argument("--output", default=HERE / "verified_side_chats.parquet")
    args = parser.parse_args()
    gold = build().join(verified_rows(args.train_ids).select("listing_id"), on="listing_id", how="semi")
    copies(gold, load_chats(gold)).write_parquet(args.output)
