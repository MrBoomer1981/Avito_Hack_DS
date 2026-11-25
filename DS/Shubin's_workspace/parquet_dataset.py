"""Хранение рабочей выгрузки в Parquet с ZSTD."""

import os
from bisect import bisect_right
from fcntl import LOCK_EX, flock
from fractions import Fraction
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory
from typing import NamedTuple

import polars as pl

from dialogue_features import build_dialogue_features
from normalize_activity import ACTIVITY_COLUMNS, NORMALIZED_COLUMNS, transform_activity


TABLE_NAMES = ("listings", "chats", "messages", "features", "validation")
INTEGER_LISTING_COLUMNS = {
    *ACTIVITY_COLUMNS, "photos_count", "description_length",
    "dates_swapped", "source_dates_swapped", "category_filled_from_title",
}
CHAT_SCHEMA = {
    "listing_id": pl.String,
    "chat_id": pl.String,
    "chat_number": pl.Int64,
    "chats_json": pl.String,
}
MESSAGE_SCHEMA = {
    "listing_id": pl.String,
    "chat_id": pl.String,
    "chat_number": pl.Int64,
    "message_number": pl.Int64,
    "sent_at": pl.String,
    "author": pl.String,
    "text": pl.String,
    "listing_period": pl.String,
}
FEATURE_SCHEMA = {"listing_id": pl.String, **dict.fromkeys(NORMALIZED_COLUMNS, pl.Float64)}


class Ratio(NamedTuple):
    name: str
    numerator: str
    denominator: str
    cutoffs: tuple[Fraction, ...]
    ranges: tuple[str, ...]
    separate_zero: bool = False

    @property
    def columns(self):
        return tuple(f"{self.name}_{label}" for label in (*self.ranges, "undefined"))

    def bin_index(self, listing):
        numerator = listing[self.numerator]
        denominator = listing[self.denominator]
        if numerator is None or denominator is None or denominator == 0:
            return len(self.ranges)
        if self.separate_zero and numerator == 0:
            return 0
        return bisect_right(self.cutoffs, Fraction(numerator, denominator)) + int(self.separate_zero)


CONTACT_CUTOFFS = (Fraction(1, 100), Fraction(3, 100))
CONTACT_RANGES = ("zero", "gt_0_lt_1pct", "1pct_to_lt_3pct", "ge_3pct")
ACTIVITY_RATIOS = (
    Ratio(
        "messages_per_chat", "messages_total", "chats_total",
        (Fraction(3), Fraction(5)), ("lt_3", "3_to_lt_5", "ge_5"),
    ),
    Ratio("chats_per_view", "chats_total", "views_total", CONTACT_CUTOFFS, CONTACT_RANGES, True),
    Ratio(
        "favorites_per_view", "favorites_total", "views_total",
        (Fraction(3, 100), Fraction(6, 100)),
        ("zero", "gt_0_lt_3pct", "3pct_to_lt_6pct", "ge_6pct"), True,
    ),
    Ratio(
        "phone_views_per_view", "phone_views_total", "views_total",
        CONTACT_CUTOFFS, CONTACT_RANGES, True,
    ),
)
RATIO_COLUMNS = tuple(column for ratio in ACTIVITY_RATIOS for column in ratio.columns)


def activity_ratio_columns(listings):
    """Закодировать диапазоны отношений исходных счётчиков."""
    columns = []
    for ratio in ACTIVITY_RATIOS:
        bins = [ratio.bin_index(listing) for listing in listings]
        for index, name in enumerate(ratio.columns):
            columns.append(pl.Series(name, [int(bin_index == index) for bin_index in bins], dtype=pl.UInt8))
    return columns


def add_semantic_features(features, path):
    """Присоединить рассчитанные командой ML признаки по listing_id."""
    semantic = pl.read_parquet(path)
    if "listing_id" not in semantic.columns:
        raise ValueError(f"В {path.name} нужен столбец listing_id.")
    semantic = semantic.with_columns(pl.col("listing_id").cast(pl.String))
    ids = semantic["listing_id"]
    if ids.null_count() or ids.is_duplicated().any() or "" in ids:
        raise ValueError(f"В {path.name} есть пустой или повторяющийся listing_id.")
    if unknown := set(ids) - set(features["listing_id"]):
        raise ValueError(f"В {path.name} неизвестный listing_id: {min(unknown)!r}.")
    excluded = {
        *features.columns[1:], *RATIO_COLUMNS, "is_deal", "derived_is_deal", "final_is_deal",
        "target", "seller_id", "messages_json", "chats_json", "embeddings",
        "possible_external_continuation_diagnostic_only", "flagged_chat_count",
    }
    if overlap := excluded.intersection(semantic.columns):
        raise ValueError(f"В {path.name} нельзя добавлять поля: {', '.join(sorted(overlap))}.")
    return features.join(semantic, on="listing_id", how="left", maintain_order="left")


def team_validation(listings, features):
    """Вход --validation для неизменённого скрипта коллеги."""
    surveys = pl.col("surveys_json").str.json_decode(pl.List(pl.Struct({"answer": pl.String})))
    category = pl.when(
        (pl.col("category_filled_from_title") == 0) & (pl.col("category") != "")
    ).then(pl.col("category"))
    answer = pl.when(surveys.list.len() == 1).then(surveys.list.first().struct.field("answer"))
    base = listings.filter(pl.col("is_deal").is_not_null()).select(
        "listing_id", "seller_id", "is_deal", category.alias("category_for_score"),
        category.fill_null("Нет данных").alias("category"), "seller_type", "close_type",
        answer.fill_null("Нет данных").alias("answer"), *ACTIVITY_COLUMNS,
    ).with_columns(pl.col("seller_type", "close_type").replace("", None).fill_null("Нет данных"))
    base = base.with_columns(pl.concat_str("seller_type", "close_type", separator=" | ").alias("seller_type_close_type"))
    return base.join(features.drop(NORMALIZED_COLUMNS), on="listing_id", validate="1:1", maintain_order="left")


def write_model_tables(directory, listings, chat_rows, message_rows,
                       listing_columns, message_columns, activity_scaler, semantic_features):
    """Записать комплект целиком во временную папку и затем опубликовать."""
    listing_schema = {
        name: pl.Int64 if name in INTEGER_LISTING_COLUMNS else pl.String
        for name in listing_columns
    }
    listing_schema["is_deal"] = pl.Int8
    listing_schema["surveys_json"] = pl.String
    listing_rows = []
    feature_rows = []
    for listing in listings:
        row = {name: listing[name] for name in listing_schema}
        for name in INTEGER_LISTING_COLUMNS.intersection(row):
            row[name] = int(row[name]) if row[name] not in (None, "") else None
        listing_rows.append(row)
        feature_rows.append({
            "listing_id": listing["listing_id"],
            **transform_activity(listing, activity_scaler),
        })

    message_schema = {**dict.fromkeys(message_columns, pl.String), **MESSAGE_SCHEMA}
    features = pl.DataFrame(feature_rows, schema=FEATURE_SCHEMA)
    features = features.hstack(activity_ratio_columns(listing_rows))
    dialogue = build_dialogue_features(listing_rows, message_rows, directory / "events.csv")
    features = features.join(dialogue, on="listing_id", validate="1:1", maintain_order="left")
    listing_table = pl.DataFrame(listing_rows, schema=listing_schema)
    validation = team_validation(listing_table, features)
    if semantic_features is not None:
        features = add_semantic_features(features, semantic_features)
    tables = (
        listing_table,
        pl.DataFrame(chat_rows, schema=CHAT_SCHEMA),
        pl.DataFrame(message_rows, schema=message_schema),
        features,
        validation,
    )

    with TemporaryDirectory(dir=directory) as staging_dir:
        staging = Path(staging_dir)
        candidate = staging / "parquet"
        candidate.mkdir()
        for name, table in zip(TABLE_NAMES, tables, strict=True):
            table.write_parquet(candidate / f"{name}.parquet", compression="zstd")
        destination = directory / "parquet"
        publish_tables(directory, candidate, destination, staging / "previous")
    return destination, len(listing_rows)


def publish_tables(directory, candidate, destination, previous):
    # Один процесс за раз публикует полностью записанный комплект.
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        flock(descriptor, LOCK_EX)
        if destination.exists():
            copytree(
                destination, candidate, dirs_exist_ok=True, symlinks=True,
                ignore=ignore_patterns(*(f"{name}.parquet" for name in TABLE_NAMES)),
            )
            destination.rename(previous)
        try:
            candidate.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise
    finally:
        os.close(descriptor)
