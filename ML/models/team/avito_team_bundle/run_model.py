"""Локальная проверка табличной модели Авито на 300 проверенных объявлениях."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


HERE = Path(__file__).resolve().parent
PROJECT_DATA = Path("Avito_Hack_DS/DS/Shubin's_workspace/cleaned_data/parquet")
CATEGORIES = ("category", "seller_type", "close_type", "answer", "seller_type_close_type")
COUNTS = ("views_total", "favorites_total", "phone_views_total", "chats_total", "messages_total")
BUYER_FLAGS = ("buyer_purchase_intent", "buyer_arrival", "intent_then_cancel", "arrival_then_positive_thanks")
HOUR = ("closing_hour_sin", "closing_hour_cos")
RATIO = (
    "messages_per_chat_lt_3", "messages_per_chat_3_to_lt_5",
    "messages_per_chat_ge_5", "messages_per_chat_undefined",
)
SELLER_SEQUENCES = (
    "arrival_then_other_reply", "arrival_then_other_sold", "arrival_then_other_address",
    "arrival_then_other_available", "sold_then_available",
)
ORIGINAL = CATEGORIES + COUNTS + BUYER_FLAGS
OPTIMIZED = tuple(c for c in ORIGINAL if c != "favorites_total") + HOUR + RATIO + SELLER_SEQUENCES
TEAM = tuple(c for c in OPTIMIZED if c != "phone_views_total")
PRESETS = {"team": TEAM, "optimized": OPTIMIZED, "original": ORIGINAL}
VALIDATION_META = ("listing_id", "seller_id", "is_deal", "category_for_score")
THRESHOLDS = (0.50, 0.45, 0.55, 0.40, 0.60, 0.35, 0.65, 0.30, 0.70)
CHAT_KEY = ["listing_id", "chat_number"]
PURCHASE = {"беру", "забираю", "хорошо, договорились", "отложите для меня"}
ARRIVAL = {"подъехал", "я на месте"}
CANCEL = {
    "не смогу приехать, извините", "извините, передумал",
    "извините, планы поменялись, не приеду", "все-таки не возьму, извините",
}
THANKS = {"спасибо, все отлично", "все супер, спасибо"}


def read_table(directory, filename, columns, key):
    frame = pl.read_parquet(directory / filename, columns=columns)
    table = pd.DataFrame(frame.to_dict(as_series=False))
    if table[key].isna().any().any() or table.duplicated(key).any():
        raise ValueError(f"{filename}: пустой или повторный ключ {key}.")
    return table


def extract_buyer_flags(data_dir, listing_ids):
    chats = read_table(data_dir, "chats.parquet", [*CHAT_KEY, "chat_id"], CHAT_KEY)
    message_key = [*CHAT_KEY, "message_number"]
    messages = read_table(
        data_dir, "messages.parquet", [*message_key, "author", "text", "listing_period"], message_key,
    )
    messages = messages.loc[
        messages.listing_id.isin(listing_ids) & messages.listing_period.isna()
        & messages.author.eq("buyer")
    ].merge(chats, on=CHAT_KEY, how="left", validate="many_to_one", indicator=True)
    if not messages["_merge"].eq("both").all():
        raise ValueError("Для части сообщений нет соответствующего чата.")
    messages["chat_id"] = messages["chat_id"].fillna("")
    messages = messages.sort_values(["listing_id", "chat_id", "chat_number", "message_number"])
    text = (
        messages.text.fillna("").str.lower().str.replace("ё", "е", regex=False)
        .str.split().str.join(" ")
    )
    phrases = text.str.strip(" .,!?…;:")
    compact = text.str.replace(r"[^а-я]+", "", regex=True)

    def matches(templates):
        normalized = {"".join(c for c in phrase if "а" <= c <= "я") for phrase in templates}
        return compact.isin(normalized)

    keys = [messages[key] for key in CHAT_KEY]
    intent = matches(PURCHASE | {"отложите для меня, пожалуйста"})
    arrived = matches(ARRIVAL | {"подъехал, у подъезда"})
    intent_before = intent.groupby(keys).cumsum() > intent
    arrival_before = arrived.groupby(keys).cumsum() > arrived
    flags = pd.DataFrame({
        "buyer_purchase_intent": phrases.isin(PURCHASE),
        "buyer_arrival": phrases.isin(ARRIVAL),
        "intent_then_cancel": intent_before & matches(CANCEL),
        "arrival_then_positive_thanks": arrival_before & matches(THANKS),
    })
    return flags.groupby(messages.listing_id).any().astype("int8")


def prepare(data_dir, features_path, fields):
    listing_columns = [
        "listing_id", "seller_id", "category", "seller_type", "close_type",
        "category_filled_from_title", "dates_swapped", "is_deal", "surveys_json", *COUNTS,
    ]
    listings = read_table(data_dir, "listings.parquet", listing_columns, ["listing_id"])
    labeled = listings.loc[listings.is_deal.notna()].copy()
    if set(labeled.is_deal) != {0, 1} or labeled.seller_id.isna().any():
        raise ValueError("В размеченных строках нужны оба значения is_deal и непустой seller_id.")

    if set(fields).intersection(BUYER_FLAGS):
        valid_ids = labeled.loc[labeled.dates_swapped.ne(1), "listing_id"]
        labeled = labeled.join(extract_buyer_flags(data_dir, valid_ids), on="listing_id", validate="one_to_one")
        labeled[list(BUYER_FLAGS)] = labeled[list(BUYER_FLAGS)].fillna(0).astype("int8")

    features = [c for c in fields if c not in ORIGINAL]
    if features:
        available = set(pl.read_parquet_schema(features_path))
        if missing := set(features) - available:
            raise ValueError(f"В {features_path.name} отсутствуют столбцы {', '.join(sorted(missing))}.")
        engineered = read_table(features_path.parent, features_path.name, ["listing_id", *features], ["listing_id"])
        if set(engineered.listing_id) != set(listings.listing_id):
            raise ValueError("Наборы listing_id в listings.parquet и таблице признаков расходятся.")
        labeled = labeled.merge(engineered, on="listing_id", validate="one_to_one")
        for field in features:
            labeled[field] = pd.to_numeric(labeled[field], errors="raise")

    labeled = labeled.astype({"listing_id": "int64", "seller_id": "int64", "is_deal": "int64"})
    labeled = labeled.sort_values("listing_id").reset_index(drop=True)
    labeled["category"] = labeled["category"].mask(labeled.category_filled_from_title.eq(1))
    surveys = labeled.surveys_json.fillna("[]").map(json.loads)
    if surveys.map(len).gt(1).any():
        raise ValueError("Ожидается максимум один ответ опроса для объявления.")
    labeled["answer"] = surveys.map(lambda answers: answers[0]["answer"] if answers else None)

    table = labeled.copy()
    for name in CATEGORIES[:-1]:
        table[name] = table[name].fillna("Нет данных").astype(str)
    table["seller_type_close_type"] = table.seller_type + " | " + table.close_type
    return labeled, table[list(fields)]


def build_model(fields):
    counts = make_pipeline(
        FunctionTransformer(np.log1p), SimpleImputer(strategy="median"), StandardScaler(),
    )
    transformers = [
        ("categories", OneHotEncoder(handle_unknown="ignore"), [c for c in fields if c in CATEGORIES]),
        ("counts", counts, [c for c in fields if c in COUNTS]),
        ("other", SimpleImputer(strategy="median", keep_empty_features=True),
         [c for c in fields if c not in CATEGORIES and c not in COUNTS]),
    ]
    return make_pipeline(
        ColumnTransformer(transformers, sparse_threshold=1.0),
        LogisticRegression(C=1.0, l1_ratio=1.0, solver="liblinear", max_iter=2000, random_state=42),
    )


def load_validation(path, fields):
    table = read_table(path.parent, path.name, [*VALIDATION_META, *fields], ["listing_id"])
    table = table.sort_values("listing_id").reset_index(drop=True)
    if set(table.is_deal) != {0, 1} or table.is_deal.isna().any() or table.seller_id.isna().any():
        raise ValueError("Таблице проверки нужны оба значения is_deal и непустые seller_id.")
    labeled = table[list(VALIDATION_META)].rename(columns={"category_for_score": "category"})
    return labeled, table[list(fields)]


def metrics(truth, prediction, category_masks):
    prediction = np.atleast_2d(prediction)
    tp = prediction @ truth
    denom = truth.sum() + prediction.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(tp)), where=denom > 0)
    sizes = category_masks.sum(axis=1)
    active = category_masks[sizes > 0]
    delta = prediction @ active.T - truth @ active.T
    mae = np.abs(delta / sizes[sizes > 0]).mean(axis=1)
    score = 20 * np.clip((f1 - .60) / .25, 0, 1) + 10 * np.clip((.15 - mae) / .14, 0, 1)
    return np.column_stack((f1, mae, score))


def evaluate(labeled, table, seed):
    truth = labeled.is_deal.to_numpy()
    groups = labeled.seller_id.to_numpy()
    category_masks = np.vstack([
        labeled.category.eq(c).to_numpy() for c in sorted(labeled.category.dropna().unique())
    ]).astype(int)

    def splits(ids, count):
        kfold = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        for train, test in kfold.split(ids, truth[ids], groups[ids]):
            yield ids[train], ids[test]

    def probabilities(train, test):
        model = build_model(table.columns).fit(table.iloc[train], truth[train])
        return model.predict_proba(table.iloc[test])[:, 1]

    outer_probability = np.empty(len(truth))
    prediction = np.empty(len(truth), dtype=bool)
    threshold_grid = np.array(THRESHOLDS)
    for train, test in splits(np.arange(len(truth)), 5):
        inner_probability = np.empty(len(truth))
        for inner_train, inner_test in splits(train, 3):
            inner_probability[inner_test] = probabilities(inner_train, inner_test)
        trials = inner_probability[train][None, :] >= threshold_grid[:, None]
        inner_scores = metrics(truth[train], trials, category_masks[:, train])[:, 2]
        threshold = threshold_grid[np.argmax(inner_scores)]
        outer_probability[test] = probabilities(train, test)
        prediction[test] = outer_probability[test] >= threshold
    return *metrics(truth, prediction, category_masks)[0], roc_auc_score(truth, outer_probability)


def main():
    candidates = (HERE / "deals", HERE.parent / PROJECT_DATA, Path.cwd() / PROJECT_DATA)
    default_data = next((p for p in candidates if (p / "listings.parquet").is_file()), candidates[1])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Папка с исходными Parquet.")
    parser.add_argument("--validation", type=Path, help="Готовая таблица локальной проверки.")
    parser.add_argument("--features", type=Path, help="Путь к отдельной таблице признаков.")
    parser.add_argument("--preset", choices=PRESETS, default="team")
    parser.add_argument("--drop", nargs="+", action="extend", default=[], metavar="ПОЛЕ")
    parser.add_argument("--add", nargs="+", action="extend", default=[], metavar="ПОЛЕ")
    parser.add_argument("--repeats", type=int, default=1, help="Число разбиений по продавцам, начиная с seed 42.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должно быть положительным.")
    if args.validation and (args.data_dir or args.features):
        parser.error("--validation используется отдельно от --data-dir и --features.")
    bundled_data = HERE / "deals"
    validation = args.validation
    if not (validation or args.data_dir or args.features):
        bundled_validation = bundled_data / "validation.parquet"
        if bundled_validation.is_file():
            validation = bundled_validation
    data_dir = args.data_dir or default_data
    bundled_features = bundled_data / "features.parquet"
    features_path = args.features or (bundled_features if bundled_features.is_file() else data_dir / "features.parquet")
    fields = list(dict.fromkeys([*PRESETS[args.preset], *args.add]))
    if missing := set(args.drop) - set(fields):
        parser.error(f"Нельзя исключить отсутствующие поля {', '.join(sorted(missing))}.")
    fields = [name for name in fields if name not in args.drop]
    if not fields:
        parser.error("Нужно оставить хотя бы один признак.")
    forbidden = {*VALIDATION_META, "target", "category_filled_from_title"}
    if forbidden.intersection(fields):
        parser.error("Идентификаторы, признаки разметки и целевую метку нельзя использовать для обучения.")
    try:
        if validation:
            labeled, table = load_validation(validation, fields)
        else:
            labeled, table = prepare(data_dir, features_path, fields)
    except (OSError, ValueError, pl.exceptions.PolarsError) as error:
        parser.error(str(error))

    print(f"Размечено: {len(labeled)}. Продавцов: {labeled.seller_id.nunique()}.")
    print(f"Признаки ({len(fields)}): {', '.join(fields)}")
    results = []
    for seed in range(42, 42 + args.repeats):
        result = evaluate(labeled, table, seed)
        results.append(result)
        f1, mae, score, auc = result
        print(f"seed={seed}  Score={score:.2f}/30  F1={f1:.4f}  CatShareMAE={mae:.2%}  ROC AUC={auc:.4f}")
    if args.repeats > 1:
        f1, mae, score, auc = np.mean(results, axis=0)
        print(f"Среднее: Score={score:.2f}/30  F1={f1:.4f}  CatShareMAE={mae:.2%}  ROC AUC={auc:.4f}")


if __name__ == "__main__":
    main()
