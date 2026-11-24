"""Хранение рабочей выгрузки в Parquet с ZSTD."""

import os
from fcntl import LOCK_EX, flock
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory

import polars as pl

from normalize_activity import ACTIVITY_COLUMNS, NORMALIZED_COLUMNS, transform_activity


TABLE_NAMES = ("listings", "chats", "messages", "features")
INTEGER_LISTING_COLUMNS = {
    *ACTIVITY_COLUMNS, "photos_count", "description_length",
    "dates_swapped", "category_filled_from_title",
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
        *NORMALIZED_COLUMNS, "is_deal", "messages_json", "chats_json", "embeddings",
        "possible_external_continuation_diagnostic_only", "flagged_chat_count",
    }
    if overlap := excluded.intersection(semantic.columns):
        raise ValueError(f"В {path.name} нельзя добавлять поля: {', '.join(sorted(overlap))}.")
    return features.join(semantic, on="listing_id", how="left", maintain_order="left")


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
    if semantic_features is not None:
        features = add_semantic_features(features, semantic_features)
    tables = (
        pl.DataFrame(listing_rows, schema=listing_schema),
        pl.DataFrame(chat_rows, schema=CHAT_SCHEMA),
        pl.DataFrame(message_rows, schema=message_schema),
        features,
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
