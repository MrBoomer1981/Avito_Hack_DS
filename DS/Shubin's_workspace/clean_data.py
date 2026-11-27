"""Удалить полные дубли и восстановить аномальные current_price по событиям.

python3 clean_data.py
    Очистить пять CSV проекта. Дубли определяются по всем исходным полям.
    Восстановить слишком большие цены и цены 0–1 ₽ по событиям.
    Без подходящего события слишком большая цена помечается как anomaly.
    Собрать listings, chats, messages, features и validation в cleaned_data/parquet (ZSTD).
    Для старого ноутбука можно записать deals.csv с --legacy-deals-csv.
    Готовые семантические признаки можно присоединить с --semantic-features.

python3 clean_data.py --listings ПУТЬ_К_CSV [--events ПУТЬ_К_СОБЫТИЯМ] [--max-price 1000000]
    Очистить другой CSV объявлений внутри DS по имеющимся столбцам.

Исходные CSV открываются на чтение. Копии пишутся в cleaned_data.
Цена при публикации сохраняется, а подозрительные значения отмечаются в price_flag.
Для пустой категории нужны два других объявления с тем же заголовком и согласной
категорией у всех совпадений. Заполнение отмечается category_filled_from_title=1.
Если закрытие раньше публикации, даты меняются местами и ставится dates_swapped=1.
В копии событий event_before_publication=1 отмечает события до публикации.
Если есть столбец region, в копию добавляется region_normalized по GeoNames RU.
При указанном country_code за пределами РФ туда записывается Anomaly.
Если город не найден в справочнике, записывается Not_found.
"""

import argparse
import csv
import json
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

from city_reference import city_key, load_city_reference
from normalize_activity import ACTIVITY_COLUMNS, fit_activity_scaler, transform_activity


WORKSPACE = Path(__file__).resolve().parent
DEALS_DIR = WORKSPACE.parent.parent / "deals"
SOURCE_DIR = DEALS_DIR / "v0_raw_csv"
OUTPUT_DIR = DEALS_DIR / "v1_cleaned_csv"
MODEL_OUTPUT_DIR = WORKSPACE / "cleaned_data"
ANOMALY_LABEL = "anomaly"
LOW_PRICE_VALUES = {"0", "1"}
REGION_ANOMALY_LABEL = "Anomaly"
REGION_NOT_FOUND_LABEL = "Not_found"
DEFAULT_MAX_PRICE = 1_000_000
FILENAMES = (
    "listings.csv",
    "events.csv",
    "messages.csv",
    "surveys.csv",
    "verified.csv",
)


def parse_price(value):
    try:
        price = Decimal(value)
    except (InvalidOperation, TypeError):
        return None
    return price if price.is_finite() else None


def is_anomalous_price(value, max_price):
    price = parse_price(value)
    return price is not None and price > max_price


def initial_price_flag(value, max_price):
    price = parse_price(value)
    if price is not None and price > max_price:
        return "Anomaly"
    if price in (0, 1):
        return "Low_price"
    return ""


def title_key(title):
    return " ".join((title or "").casefold().split())


def categories_by_title(source):
    """Для каждого заголовка собрать исходные категории и уникальные ID объявлений."""
    groups = {}
    with source.open(encoding="utf-8-sig", newline="") as file:
        for listing in csv.DictReader(file):
            title = title_key(listing["title"])
            category = (listing["category"] or "").strip()
            listing_id = (listing["listing_id"] or "").strip()
            if title and category and listing_id and listing.get("category_filled_from_title") != "1":
                groups.setdefault(title, {}).setdefault(category, set()).add(listing_id)
    matches = {}
    for title, categories in groups.items():
        if len(categories) == 1:
            category, ids = next(iter(categories.items()))
            if len(ids) >= 2:
                matches[title] = (category, ids)
    return matches


def ordered_listing_period(published_at, closed_at):
    """Вернуть даты по порядку и признак перестановки, если даты сравнимы."""
    try:
        published = datetime.fromisoformat((published_at or "").strip())
        closed = datetime.fromisoformat((closed_at or "").strip())
        if closed < published:
            return closed, published, True
    except (ValueError, TypeError):
        return None
    return published, closed, False


def load_publication_times(listings_path):
    """Прочитать даты публикации из уже очищенных объявлений."""
    times = {}
    with listings_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"listing_id", "published_at"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"Для проверки событий в {listings_path.name} нужны listing_id и published_at.")
        for listing in reader:
            listing_id = listing["listing_id"]
            if not listing_id:
                continue
            try:
                published = datetime.fromisoformat((listing["published_at"] or "").strip())
            except ValueError:
                published = None
            if times.setdefault(listing_id, published) != published:
                times[listing_id] = None
    return times


def before_publication_flag(event_time, published):
    if published is None:
        return ""
    try:
        return "1" if datetime.fromisoformat(event_time.strip()) < published else "0"
    except (ValueError, TypeError):
        return ""


def parse_message_time(value):
    try:
        return datetime.fromisoformat((value or "").strip())
    except ValueError:
        return None


def message_period(sent_at, period):
    """Явно отметить реплики за границами периода или с неопределённым временем."""
    if sent_at is None or period is None:
        return "unknown"
    published, closed, _ = period
    try:
        if sent_at < published:
            return "before_publication"
        if sent_at > closed:
            return "after_closing"
    except TypeError:
        return "unknown"
    return None


def group_chats(log, period):
    """Сгруппировать все реплики без изменения исходных полей."""
    chats = {}
    for index, message in enumerate(log):
        chat_id = message["chat_id"]
        # Без chat_id нельзя связать реплику с другими сообщениями.
        chat_key = chat_id if chat_id and chat_id.strip() else index
        sent_at = parse_message_time(message["sent_at"])
        chats.setdefault(chat_key, []).append((sent_at, message))

    def message_order(item):
        sent_at, _ = item
        # Сортируем сравнимые метки времени. Неизвестные оставляем в конце.
        return sent_at is None, sent_at is not None and sent_at.tzinfo is not None, sent_at

    grouped = []
    for chat in chats.values():
        chat.sort(key=message_order)
        chat_id = chat[0][1]["chat_id"]
        messages = []
        for number, (sent_at, message) in enumerate(chat, start=1):
            entry = {key: value for key, value in message.items() if key != "chat_id"}
            entry["message_number"] = number
            status = message_period(sent_at, period)
            if status is not None:
                entry["listing_period"] = status
            messages.append(entry)
        grouped.append({"chat_id": chat_id, "messages": messages})
    return grouped


def find_price_updates(max_price):
    """Найти подходящие замены для слишком больших цен и цен 0–1 ₽."""
    listing_periods = {}
    with (SOURCE_DIR / "listings.csv").open(encoding="utf-8-sig", newline="") as file:
        for listing in csv.DictReader(file):
            current_price = listing["current_price"]
            low_price = current_price in LOW_PRICE_VALUES
            if not low_price and not is_anomalous_price(current_price, max_price):
                continue
            period = ordered_listing_period(listing["published_at"], listing["closed_at"])
            if period is None:
                continue
            published, closed, _ = period
            listing_periods[listing["listing_id"]] = (published, closed, low_price)

    latest_changes = {}
    with (SOURCE_DIR / "events.csv").open(encoding="utf-8-sig", newline="") as file:
        for event in csv.DictReader(file):
            listing_id = event["listing_id"]
            if event["event_type"] != "price_change" or listing_id not in listing_periods:
                continue

            published, closed, _ = listing_periods[listing_id]
            try:
                event_time = datetime.fromisoformat((event["event_time"] or "").strip())
                if not published <= event_time <= closed:
                    continue
            except (ValueError, TypeError):
                continue

            latest = latest_changes.get(listing_id)
            if latest is None or event_time > latest[0]:
                latest_changes[listing_id] = (event_time, {event["new_price"]})
            elif event_time == latest[0]:
                latest[1].add(event["new_price"])

    updates = {}
    for listing_id, (_, prices) in latest_changes.items():
        if len(prices) != 1:
            continue
        price = next(iter(prices))
        try:
            amount = int(price)
        except ValueError:
            continue
        lower_bound = 1 if listing_periods[listing_id][2] else 0
        if lower_bound < amount <= max_price:
            updates[listing_id] = price
    return updates


def clean_csv(source, destination, price_updates=None, *, max_price, deduplicate=True,
              cities=None, publication_times=None):
    """Записать очищенную копию и вернуть счётчики строк и изменений."""
    if source.resolve() == destination.resolve():
        raise ValueError("Путь к копии совпадает с путём к исходнику.")

    seen = set()
    total = 0
    removed = 0
    marked = 0
    swapped = 0
    early_events = 0

    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        staged = Path(staging_dir) / destination.name
        with (
            source.open("r", encoding="utf-8-sig", newline="") as input_file,
            staged.open("w", encoding="utf-8", newline="") as output_file,
        ):
            reader = csv.reader(input_file)
            header = next(reader, None)
            if not header:
                raise ValueError(f"В файле {source.name} нет заголовка.")
            price_column = None
            has_categories = price_updates is not None and {"listing_id", "title", "category"}.issubset(header)
            if price_updates is not None:
                if "current_price" in header:
                    price_column = header.index("current_price")
                elif not has_categories and "price" not in header and not {"published_at", "closed_at"}.issubset(header):
                    raise ValueError(f"В {source.name} нет нужных столбцов для очистки объявлений.")
            id_column = header.index("listing_id") if price_updates else None
            region_column = None
            if cities is not None and "region" in header:
                region_column = header.index("region")
                if "region_normalized" not in header:
                    header.append("region_normalized")
                normalized_column = header.index("region_normalized")
                country_column = header.index("country_code") if "country_code" in header else None
            dates_flag_column = None
            if price_updates is not None and {"published_at", "closed_at"}.issubset(header):
                published_column = header.index("published_at")
                closed_column = header.index("closed_at")
                if "dates_swapped" not in header:
                    header.append("dates_swapped")
                dates_flag_column = header.index("dates_swapped")
            event_flag_column = None
            if publication_times is not None:
                if not {"listing_id", "event_time"}.issubset(header):
                    raise ValueError(f"Для проверки событий в {source.name} нужны listing_id и event_time.")
                event_listing_column = header.index("listing_id")
                event_time_column = header.index("event_time")
                if "event_before_publication" not in header:
                    header.append("event_before_publication")
                event_flag_column = header.index("event_before_publication")
            price_flag_column = None
            if price_updates is not None and "price" in header:
                initial_price_column = header.index("price")
                if "price_flag" not in header:
                    header.append("price_flag")
                price_flag_column = header.index("price_flag")
            if has_categories:
                matches = categories_by_title(source)
                listing_id_column = header.index("listing_id")
                title_column = header.index("title")
                category_column = header.index("category")
                if "category_filled_from_title" not in header:
                    header.append("category_filled_from_title")
                category_flag = header.index("category_filled_from_title")

            writer = csv.writer(output_file)
            writer.writerow(header)
            for row in reader:
                total += 1
                if deduplicate:
                    key = tuple(row)
                    if key in seen:
                        removed += 1
                        continue
                    seen.add(key)
                if dates_flag_column is not None:
                    row.extend([""] * (len(header) - len(row)))
                    period = ordered_listing_period(row[published_column], row[closed_column])
                    if period is not None and period[2]:
                        row[published_column], row[closed_column] = row[closed_column], row[published_column]
                        row[dates_flag_column] = "1"
                        swapped += 1
                    elif row[dates_flag_column] != "1":
                        row[dates_flag_column] = "0"
                if price_column is not None and price_column < len(row):
                    current_price = row[price_column]
                    high_price = is_anomalous_price(current_price, max_price)
                    if high_price or current_price in LOW_PRICE_VALUES:
                        new_price = price_updates.get(row[id_column]) if id_column is not None else None
                        if new_price is not None:
                            row[price_column] = new_price
                        elif high_price:
                            row[price_column] = ANOMALY_LABEL
                            marked += 1
                if region_column is not None:
                    country = ""
                    if country_column is not None and country_column < len(row):
                        country = row[country_column].strip().upper()
                    city = REGION_NOT_FOUND_LABEL
                    if country and country != "RU":
                        city = REGION_ANOMALY_LABEL
                    elif region_column < len(row):
                        city = cities.get(city_key(row[region_column]), REGION_NOT_FOUND_LABEL)
                    row.extend([""] * (normalized_column + 1 - len(row)))
                    row[normalized_column] = city
                if event_flag_column is not None:
                    row.extend([""] * (len(header) - len(row)))
                    published = publication_times.get(row[event_listing_column])
                    flag = before_publication_flag(row[event_time_column], published)
                    row[event_flag_column] = flag
                    if flag == "1":
                        early_events += 1
                if price_flag_column is not None:
                    row.extend([""] * (len(header) - len(row)))
                    row[price_flag_column] = initial_price_flag(row[initial_price_column], max_price)
                if has_categories:
                    row.extend([""] * (len(header) - len(row)))
                    if not row[category_column].strip():
                        row[category_flag] = "0"
                        listing_id = row[listing_id_column].strip()
                        match = matches.get(title_key(row[title_column]))
                        if listing_id and match:
                            category, ids = match
                            if len(ids) - int(listing_id in ids) >= 2:
                                row[category_column] = category
                                row[category_flag] = "1"
                    elif row[category_flag] != "1":
                        row[category_flag] = "0"
                writer.writerow(row)

        staged.replace(destination)

    return total, total - removed, removed, marked, swapped, early_events


def load_deal_inputs(directory):
    """Связать очищенные объявления, опросы, сообщения и метки по listing_id."""
    with (directory / "listings.csv").open(encoding="utf-8", newline="") as file:
        listings = {}
        for row in csv.DictReader(file):
            listing_id = row["listing_id"]
            if not listing_id or listing_id in listings:
                raise ValueError(f"Пустой или повторяющийся listing_id в listings.csv: {listing_id!r}")
            listings[listing_id] = row

    survey_answers = {}
    with (directory / "surveys.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            listing_id = row.pop("listing_id")
            if listing_id not in listings:
                raise ValueError(f"Неизвестный listing_id в surveys.csv: {listing_id!r}")
            survey_answers.setdefault(listing_id, []).append(row)

    messages = {}
    with (directory / "messages.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        message_columns = tuple(reader.fieldnames or ())
        for row in reader:
            listing_id = row.pop("listing_id")
            if listing_id not in listings:
                raise ValueError(f"Неизвестный listing_id в messages.csv: {listing_id!r}")
            messages.setdefault(listing_id, []).append(row)

    verified_labels = {}
    with (directory / "verified.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            listing_id = row["listing_id"]
            if listing_id not in listings or listing_id in verified_labels:
                raise ValueError(f"Неизвестный или повторяющийся listing_id в verified.csv: {listing_id!r}")
            verified_labels[listing_id] = row["is_deal"]

    return listings, survey_answers, messages, verified_labels, message_columns


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def model_date_flags(source_dates_swapped, period):
    """Разделить историю исправления дат и пригодность интервала для модели."""
    return {
        "source_dates_swapped": source_dates_swapped,
        # Модель пропускает переписку, если dates_swapped равно 1.
        "dates_swapped": int(period is None or period[2]),
    }


def write_deals_table(directory, listings, survey_answers, messages, verified_labels, activity_scaler):
    """Собрать совместимый CSV для ноутбуков, использующих messages_json."""
    listing_columns = (
        "listing_id", "seller_id", "seller_type", "category", "close_type",
        *ACTIVITY_COLUMNS,
        "dates_swapped", "price_flag", "category_filled_from_title",
        "published_at", "closed_at",
    )
    columns = (
        *listing_columns, "is_deal", "surveys_json", "messages_json", "chats_json",
        "source_dates_swapped",
    )
    destination = directory / "deals.csv"
    with TemporaryDirectory(dir=directory) as staging_dir:
        staged = Path(staging_dir) / destination.name
        with staged.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for listing_id, listing in listings.items():
                row = {column: listing[column] for column in listing_columns}
                row["is_deal"] = verified_labels.get(listing_id, "")
                row["surveys_json"] = compact_json(survey_answers.get(listing_id, []))
                log = messages.get(listing_id, [])
                period = ordered_listing_period(listing.get("published_at"), listing.get("closed_at"))
                row.update(model_date_flags(listing["dates_swapped"], period))
                row["chats_json"] = compact_json(group_chats(log, period))
                row["messages_json"] = compact_json(sorted(log, key=lambda message: message["sent_at"] or ""))
                row.update(transform_activity(listing, activity_scaler, columns=ACTIVITY_COLUMNS))
                writer.writerow(row)
        staged.replace(destination)
    return destination, len(listings)


def model_chat_rows(listings, messages):
    chat_rows = []
    message_rows = []
    for listing_id, listing in listings.items():
        period = ordered_listing_period(listing.get("published_at"), listing.get("closed_at"))
        chats = group_chats(messages.get(listing_id, []), period)
        for number, chat in enumerate(chats, start=1):
            chat_key = {"listing_id": listing_id, "chat_id": chat["chat_id"], "chat_number": number}
            chat_rows.append({**chat_key, "chats_json": compact_json(chat)})
            message_rows.extend({**message, **chat_key} for message in chat["messages"])
    return chat_rows, message_rows


def main():
    parser = argparse.ArgumentParser(description="Очистка CSV с объявлениями Авито.")
    parser.add_argument("--listings", type=Path, help="Другая выборка CSV внутри DS или deals.")
    parser.add_argument("--events", type=Path, help="Журнал событий внутри DS или deals.")
    parser.add_argument("--max-price", type=int, default=DEFAULT_MAX_PRICE,
                        help="Максимальная допустимая цена в рублях (по умолчанию 1000000).")
    parser.add_argument("--legacy-deals-csv", action="store_true",
                        help="Дополнительно собрать deals.csv для старых ноутбуков.")
    parser.add_argument("--semantic-features", type=Path,
                        help="Готовый Parquet с семантическими признаками по listing_id.")
    args = parser.parse_args()
    if args.max_price <= 0:
        parser.error("--max-price должен быть больше нуля.")
    if args.events is not None and args.listings is None:
        parser.error("--events используется вместе с --listings.")
    if args.listings is not None and (args.legacy_deals_csv or args.semantic_features is not None):
        parser.error("Параметры выгрузки для модели используются при полной очистке.")
    if OUTPUT_DIR.resolve() != OUTPUT_DIR:
        parser.error(f"{OUTPUT_DIR} должна быть обычной папкой.")
    OUTPUT_DIR.mkdir(exist_ok=True)
    cities = load_city_reference()

    if args.listings is not None:
        allowed_roots = (WORKSPACE.parent, DEALS_DIR)
        source = args.listings.resolve()
        if not any(parent in source.parents for parent in allowed_roots) or not source.is_file():
            parser.error("--listings должен указывать на существующий файл внутри DS или deals.")
        destination = OUTPUT_DIR / f"{source.stem}_marked.csv"
        events_source = None
        if args.events is not None:
            events_source = args.events.resolve()
            if not any(parent in events_source.parents for parent in allowed_roots) or not events_source.is_file():
                parser.error("--events должен указывать на существующий файл внутри DS или deals.")
            events_destination = OUTPUT_DIR / f"{events_source.stem}_marked.csv"
            destinations = {destination.resolve(), events_destination.resolve()}
            if len(destinations) != 2 or destinations & {source, events_source}:
                parser.error("Входные файлы и очищенные копии должны иметь разные пути.")
        try:
            _, _, _, marked, swapped, _ = clean_csv(
                source, destination, {}, max_price=args.max_price, deduplicate=False,
                cities=cities,
            )
            if events_source is not None:
                _, _, _, _, _, early = clean_csv(
                    events_source, events_destination, max_price=args.max_price, deduplicate=False,
                    publication_times=load_publication_times(destination),
                )
        except ValueError as error:
            parser.error(str(error))
        print(f"Отмечено как anomaly в current_price: {marked}")
        print(f"Переставлены даты: {swapped}")
        print(f"Копия сохранена: {destination}")
        if events_source is not None:
            print(f"Событий до публикации: {early}")
            print(f"Копия сохранена: {events_destination}")
        return

    try:
        from polars.exceptions import PolarsError

        from parquet_dataset import write_model_tables
    except ModuleNotFoundError as error:
        if error.name != "polars":
            raise
        parser.error("Для сборки Parquet установите зависимости из requirements.txt.")

    price_updates = find_price_updates(args.max_price)
    total_removed = 0
    total_marked = 0
    total_swapped = 0
    total_early = 0
    publication_times = None

    print("Файл\tИсходных строк\tОсталось\tУдалено дублей")
    for filename in FILENAMES:
        total, remaining, removed, marked, swapped, early = clean_csv(
            SOURCE_DIR / filename,
            OUTPUT_DIR / filename,
            price_updates if filename == "listings.csv" else None,
            max_price=args.max_price,
            cities=cities if filename == "listings.csv" else None,
            publication_times=publication_times if filename == "events.csv" else None,
        )
        if filename == "listings.csv":
            publication_times = load_publication_times(OUTPUT_DIR / filename)
        total_removed += removed
        total_marked += marked
        total_swapped += swapped
        total_early += early
        print(f"{filename}\t{total}\t{remaining}\t{removed}")

    print(f"Всего удалено дублей: {total_removed}")
    print(f"Переставлены даты: {total_swapped}")
    print(f"Событий до публикации: {total_early}")
    print(f"Восстановлено значений current_price по событиям: {len(price_updates)}")
    print(f"Отмечено как anomaly в current_price: {total_marked}")
    try:
        MODEL_OUTPUT_DIR.mkdir(exist_ok=True)
        listings, survey_answers, messages, verified_labels, message_columns = load_deal_inputs(OUTPUT_DIR)
        # Для кросс-валидации параметры пересчитываются внутри каждого фолда.
        activity_scaler = fit_activity_scaler(listings[listing_id] for listing_id in verified_labels)
        listing_columns = (*next(iter(listings.values())), "source_dates_swapped")
        listing_rows = [
            {
                **listing,
                **model_date_flags(
                    listing["dates_swapped"],
                    ordered_listing_period(listing["published_at"], listing["closed_at"]),
                ),
                "is_deal": int(label) if (label := verified_labels.get(listing_id)) else None,
                "surveys_json": compact_json(survey_answers.get(listing_id, [])),
            }
            for listing_id, listing in listings.items()
        ]
        chat_rows, message_rows = model_chat_rows(listings, messages)
        dataset, count = write_model_tables(
            MODEL_OUTPUT_DIR, listing_rows, chat_rows, message_rows, listing_columns,
            message_columns, activity_scaler, args.semantic_features,
        )
        if args.legacy_deals_csv:
            deals_path, _ = write_deals_table(
                MODEL_OUTPUT_DIR, listings, survey_answers, messages, verified_labels, activity_scaler,
            )
            print(f"CSV для совместимости: {deals_path}")
    except (OSError, ValueError, PolarsError) as error:
        parser.error(str(error))
    print(f"Данные для модели: {dataset} ({count} объявлений)")


if __name__ == "__main__":
    main()
