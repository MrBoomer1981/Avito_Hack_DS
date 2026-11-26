"""Собрать экспериментальную витрину 26_74 для объявлений с проверенной меткой."""

import json
from pathlib import Path
import re
import sys

import polars as pl

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data_and_info" / "data"
MODEL = HERE.parents[1] / "ML" / "models" / "team" / "avito_team_model_26_74"

sys.path.insert(0, str(MODEL / "source"))
from test_dialog_signals import KEY, preclose_messages


FEATURE = "tail_unanswered_question_share"
QUESTION = re.compile(
    r"(?:(?:здравствуйте|привет|добрый (?:день|вечер))\W+)?"
    r"(?:(?:еще )?актуально|продаете еще|можно посмотреть|(?:а )?где находитесь|"
    r"доставка возможна|когда можно забрать|сколько будет стоить доставка|"
    r"подскажите,? есть ли в наличии)"
)


def implicit_question(text):
    phrase = text.lower().replace("ё", "е").strip().rstrip(" .,!)🙂👍🙏")
    return bool(QUESTION.fullmatch(phrase))


def verified_rows():
    labels = pl.read_csv(DATA / "verified.csv")
    ids = labels["listing_id"].to_list()
    fields = json.loads((MODEL / "metrics.json").read_text(encoding="utf-8"))["base_features"]
    features = (pl.scan_parquet(MODEL / "features.parquet").filter(pl.col("listing_id").is_in(ids))
                .select("listing_id", *fields).collect())
    sellers = (pl.scan_csv(DATA / "listings.csv").filter(pl.col("listing_id").is_in(ids))
               .select("listing_id", "seller_id").unique().collect())
    rows = labels.join(sellers, on="listing_id", validate="1:1").join(
        features, on="listing_id", validate="1:1"
    ).sort("listing_id")
    if rows.height != labels.height or rows["seller_id"].null_count() or set(rows["is_deal"]) != {0, 1}:
        raise ValueError("Проверьте соответствие меток, продавцов и входных признаков.")
    return rows


def build():
    gold = verified_rows()
    directory = HERE / "cleaned_data" / "parquet"
    listings = pl.read_parquet(directory / "listings.parquet").filter(
        pl.col("listing_id").cast(pl.Int64).is_in(gold["listing_id"].to_list())
        & pl.col("dates_swapped").ne(1)
    ).with_columns(pl.col("published_at", "closed_at").str.to_datetime())
    messages = preclose_messages(directory, listings)
    chats = messages.group_by(KEY).agg(
        pl.col("author").eq("buyer").any().alias("has_buyer"),
        pl.col("author", "text").last(),
    ).filter(pl.col("has_buyer"))
    buyer = pl.col("author") == "buyer"
    text = pl.col("text").fill_null("")
    old = buyer & text.str.contains("?", literal=True)
    new = old | (buyer & text.map_elements(implicit_question, return_dtype=pl.Boolean))
    ratios = chats.group_by("listing_id").agg(
        old.mean().alias("baseline"), new.mean().alias("candidate")
    ).with_columns(pl.col("listing_id").cast(pl.Int64))
    data = gold.join(ratios, on="listing_id", how="left", validate="1:1")
    # Применяем поправку только там, где удалось воспроизвести исходный признак.
    return data.with_columns(
        pl.when((pl.col(FEATURE) - pl.col("baseline")).abs() < 1e-10)
        .then(pl.col("candidate")).otherwise(pl.col(FEATURE)).alias(FEATURE)
    ).drop("baseline", "candidate")


if __name__ == "__main__":
    build().write_parquet(HERE / "verified_tail_questions.parquet")
