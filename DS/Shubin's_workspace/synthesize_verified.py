"""Создать варианты размеченных объявлений для модели avito_team_model_26_74."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import polars as pl


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_and_info" / "data"
MODEL = HERE.parents[1] / "ML" / "models" / "team" / "avito_team_model_26_74"
DEFAULT_OUTPUTS = {
    "survey": HERE / "synthetic_verified.parquet",
    "hour": HERE / "synthetic_verified_hour.parquet",
    "hour_all": HERE / "synthetic_verified_hour_all.parquet",
}
MISSING = "Нет данных"


def selected(listing_id):
    # Фиксированная вероятность 1/4 независимо от метки и состава фолда.
    digest = hashlib.sha256(f"mask-survey-v1/{listing_id}".encode()).digest()
    return digest[0] < 64


def verified_rows(train_ids=None):
    labels = pl.read_csv(DATA / "verified.csv")
    if labels["listing_id"].null_count() or not labels["listing_id"].is_unique().all():
        raise ValueError("У проверенных объявлений должен быть уникальный ID.")
    if labels.filter(~pl.col("is_deal").is_in([0, 1]).fill_null(False)).height:
        raise ValueError("Ожидаются метки 0 и 1.")
    if train_ids is not None:
        ids = pl.read_csv(train_ids, columns=["listing_id"]).unique()
        if ids.join(labels, on="listing_id", how="anti").height:
            raise ValueError("В списке обучения есть ID без проверенной метки.")
        labels = labels.join(ids, on="listing_id", how="semi")
    fields = json.loads((MODEL / "metrics.json").read_text(encoding="utf-8"))["base_features"]
    verified_ids = labels["listing_id"].to_list()
    features = (pl.scan_parquet(MODEL / "features.parquet")
                .filter(pl.col("listing_id").is_in(verified_ids))
                .select("listing_id", *fields).collect())
    sellers = (pl.scan_csv(DATA / "listings.csv")
               .filter(pl.col("listing_id").is_in(verified_ids))
               .select("listing_id", "seller_id").unique().collect())
    rows = labels.join(sellers, on="listing_id", validate="1:1").join(
        features, on="listing_id", validate="1:1"
    ).sort("listing_id")
    if rows.height != labels.height or rows["seller_id"].null_count():
        raise ValueError("Для части проверенных объявлений отсутствуют признаки или продавец.")
    if any(x <= 0 for x in verified_ids):
        raise ValueError("Отрицательные ID зарезервированы для синтетических строк.")
    return rows


def masked_examples(rows):
    eligible = rows.filter(pl.col("answer").is_not_null() & (pl.col("answer") != MISSING))
    ids = [i for i in eligible["listing_id"] if selected(i)]
    return eligible.filter(pl.col("listing_id").is_in(ids)).with_columns(
        pl.col("listing_id").alias("source_listing_id"),
        (-2 * pl.col("listing_id")).alias("listing_id"),
        pl.lit(MISSING).alias("answer"),
    )


def shifted_examples(rows, *, all_rows=False):
    # Общий сдвиг всех временных отметок сохраняет порядок и интервалы.
    eligible = rows.filter(pl.all_horizontal(pl.col("closing_hour_sin", "closing_hour_cos").is_not_null()))
    if all_rows and eligible.height != rows.height:
        raise ValueError("Для равномерного сдвига требуется время закрытия у каждой строки.")
    offsets = []
    for listing_id in eligible["listing_id"]:
        digest = hashlib.sha256(f"shift-hour-v1/{listing_id}".encode()).digest()
        direction = 1 if digest[1] % 2 else -1
        offsets.append(direction if all_rows or digest[0] < 64 else 0)
    eligible = eligible.with_columns(pl.Series("hour_shift", offsets, dtype=pl.Int8))
    angle = pl.col("hour_shift") * (math.pi / 12)
    sine, cosine = pl.col("closing_hour_sin"), pl.col("closing_hour_cos")
    return eligible.filter(pl.col("hour_shift") != 0).with_columns(
        pl.col("listing_id").alias("source_listing_id"),
        (-2 * pl.col("listing_id") - 1).alias("listing_id"),
        (sine * angle.cos() + cosine * angle.sin()).alias("closing_hour_sin"),
        (cosine * angle.cos() - sine * angle.sin()).alias("closing_hour_cos"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ids", type=Path, help="CSV с listing_id реального train-фолда")
    parser.add_argument("--variant", choices=DEFAULT_OUTPUTS, default="survey")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = verified_rows(args.train_ids)
    if args.variant == "survey":
        examples = masked_examples(rows)
    else:
        examples = shifted_examples(rows, all_rows=args.variant == "hour_all")
    output = args.output or DEFAULT_OUTPUTS[args.variant]
    examples.write_parquet(output)
    print(f"{output.name}: {examples.height} строк")
