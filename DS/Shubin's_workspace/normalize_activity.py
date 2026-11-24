"""Подготовить пять счётчиков активности для логистической регрессии.

python3 clean_data.py
    Записать нормализованные значения в существующие столбцы счётчиков
    в cleaned_data/deals.csv. Параметры рассчитываются по объявлениям из verified.csv.

python3 normalize_activity.py --train-ids train.csv --output fold_activity.csv
    Для кросс-валидации вычислить параметры только по ID обучающей части.
    CSV со списком ID должен содержать столбец listing_id. Используйте признаки
    из fold_activity.csv для этого фолда, объединив таблицы по listing_id.
"""

import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, pstdev
from tempfile import TemporaryDirectory


WORKSPACE = Path(__file__).resolve().parent
CLEANED_DATA = WORKSPACE / "cleaned_data"
ACTIVITY_COLUMNS = (
    "views_total",
    "favorites_total",
    "phone_views_total",
    "chats_total",
    "messages_total",
)
NORMALIZED_COLUMNS = tuple(f"{column}_sqrt_scaled" for column in ACTIVITY_COLUMNS)


def activity_roots(row):
    roots = []
    for column in ACTIVITY_COLUMNS:
        try:
            count = float(row[column])
        except (KeyError, TypeError, ValueError, OverflowError):
            count = float("nan")
        if not count.is_integer() or count < 0:
            raise ValueError(
                f"Объявление {row.get('listing_id')!r}, {column}: "
                f"ожидался неотрицательный целый счётчик, получено {row.get(column)!r}."
            )
        roots.append(sqrt(count))
    return roots


def fit_activity_scaler(training_rows):
    """Вычислить параметры стандартизации корней на обучающей части."""
    roots = [activity_roots(row) for row in training_rows]
    if not roots:
        raise ValueError("Для расчёта параметров нужен хотя бы один обучающий ID.")
    return tuple((mean(values), pstdev(values) or 1.0) for values in zip(*roots))


def transform_activity(row, scaler, *, columns=NORMALIZED_COLUMNS):
    """Использовать параметры обучающей части для любого объявления."""
    return {
        column: (root - center) / scale
        for column, root, (center, scale) in zip(
            columns, activity_roots(row), scaler, strict=True
        )
    }


def read_rows(path, required_columns=()):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"listing_id", *required_columns}.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: отсутствуют столбцы {', '.join(sorted(missing))}.")
        for row in reader:
            listing_id = (row["listing_id"] or "").strip()
            if not listing_id or listing_id in rows:
                raise ValueError(f"{path}, строка {reader.line_num}: пустой или повторный listing_id.")
            rows[listing_id] = row
    return rows


def normalize_activity(listings_path, train_ids_path, output_path):
    destination = output_path.resolve()
    if WORKSPACE not in destination.parents:
        raise ValueError("Результат нужно сохранить внутри рабочей папки.")
    if destination in {listings_path.resolve(), train_ids_path.resolve(), CLEANED_DATA / "deals.csv"}:
        raise ValueError("Для результата укажите отдельный CSV.")

    listings = read_rows(listings_path, ACTIVITY_COLUMNS)
    train_ids = read_rows(train_ids_path)
    unknown_ids = train_ids.keys() - listings.keys()
    if unknown_ids:
        raise ValueError(
            f"В таблице объявлений отсутствуют {len(unknown_ids)} обучающих ID. "
            f"Первый из них — {min(unknown_ids)!r}."
        )
    scaler = fit_activity_scaler(listings[listing_id] for listing_id in train_ids)

    with TemporaryDirectory(dir=output_path.parent) as directory:
        staged = Path(directory) / output_path.name
        with staged.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("listing_id", *NORMALIZED_COLUMNS))
            writer.writeheader()
            for listing_id, row in listings.items():
                writer.writerow({"listing_id": listing_id, **transform_activity(row, scaler)})
        staged.replace(output_path)
    return len(listings), len(train_ids)


def main():
    parser = argparse.ArgumentParser(description="Корень и стандартизация счётчиков Авито.")
    parser.add_argument("--listings", type=Path, default=CLEANED_DATA / "listings.csv",
                        help="Очищенная таблица объявлений со счётчиками.")
    parser.add_argument("--train-ids", type=Path, default=CLEANED_DATA / "verified.csv",
                        help="CSV с обучающими listing_id. По умолчанию — cleaned_data/verified.csv.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Путь к отдельной таблице нормализованных признаков для эксперимента.")
    args = parser.parse_args()
    try:
        listing_count, training_count = normalize_activity(args.listings, args.train_ids, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Сохранено: {args.output} ({listing_count} объявлений, параметры по {training_count}).")


if __name__ == "__main__":
    main()
