"""Справочник российских населённых пунктов на основе GeoNames (CC BY 4.0).

Выгрузки для обновления справочника:
https://download.geonames.org/export/dump/RU.zip
https://download.geonames.org/export/dump/alternatenames/RU.zip
Запуск: python3 city_reference.py АРХИВ_МЕСТ АРХИВ_НАЗВАНИЙ
"""

import argparse
import csv
import gzip
import io
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


REFERENCE = Path(__file__).resolve().with_name("ru_city_names.tsv.gz")
PLACE_CODES = {"PPL", "PPLC", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLA5"}
MIN_POPULATION = 500
RUSSIAN_NAME = re.compile(r"[А-Яа-яЁё0-9 .’'\-–]+")
LOCAL_ALIASES = {"Екб": "Екатеринбург", "Н. Новгород": "Нижний Новгород"}


def city_key(name):
    name = unicodedata.normalize("NFKC", name).strip().casefold()
    name = re.sub(r"^(?:г\s*\.\s*|город\s+)", "", name)
    return " ".join(re.split(r"[\s\-‐‑‒–—]+", name.replace("ё", "е"))).strip()


def load_city_reference():
    with gzip.open(REFERENCE, "rt", encoding="utf-8", newline="") as file:
        return dict(csv.reader(file, delimiter="\t"))


def geonames_rows(archive):
    with ZipFile(archive) as zipped, zipped.open("RU.txt") as data:
        yield from csv.reader(io.TextIOWrapper(data, encoding="utf-8"),
                              delimiter="\t", quoting=csv.QUOTE_NONE)


def russian_name(primary, names):
    """Выбрать однозначное современное русское название из GeoNames."""
    preferred = {name for lang, name, flag, _, _ in names if lang == "ru" and flag}
    if len(preferred) == 1:
        return next(iter(preferred))
    if RUSSIAN_NAME.fullmatch(primary) and (not preferred or primary in preferred):
        return primary
    if preferred:
        return None
    russian = {name for lang, name, _, short, colloquial in names
               if lang == "ru" and not short and not colloquial and RUSSIAN_NAME.fullmatch(name)}
    if len(russian) == 1:
        return next(iter(russian))
    unlabelled = {name for lang, name, flag, short, colloquial in names
                  if not lang and not short and not colloquial and RUSSIAN_NAME.fullmatch(name)
                  and (flag or not russian)}
    if len(unlabelled) == 1:
        return next(iter(unlabelled))
    return None


def build_reference(places_archive, names_archive):
    places = {
        row[0]: (row[1], row[2]) for row in geonames_rows(places_archive)
        if row[6] == "P" and row[7] in PLACE_CODES and row[8] == "RU"
        and (row[7] != "PPL" or int(row[14] or 0) >= MIN_POPULATION)
    }
    names = defaultdict(list)
    for row in geonames_rows(names_archive):
        _, place_id, lang, name, preferred, short, colloquial, historic, _, end = row
        if place_id in places and lang in {"ru", "en", "abbr", ""} and not historic and not end:
            names[place_id].append((lang, name, preferred, short, colloquial))

    canonical = defaultdict(set)
    aliases = defaultdict(set)
    for place_id, (primary, ascii_name) in places.items():
        variants = names.get(place_id, ())
        city = russian_name(primary, variants)
        if city is None:
            continue
        canonical[city_key(city)].add(city)
        for alias in {primary, ascii_name, *(v[1] for v in variants)}:
            aliases[city_key(alias)].add(city)

    for alias, city in LOCAL_ALIASES.items():
        if canonical.get(city_key(city)) == {city}:
            aliases[city_key(alias)].add(city)

    # Каноническое совпадение имеет приоритет перед совпадением по синониму.
    index = {key: next(iter(values)) for key, values in (aliases | canonical).items()
             if key and len(values) == 1}
    with TemporaryDirectory(dir=REFERENCE.parent) as tmp:
        staged = Path(tmp) / REFERENCE.name
        with gzip.open(staged, "wt", encoding="utf-8", newline="") as file:
            csv.writer(file, delimiter="\t").writerows(sorted(index.items()))
        staged.replace(REFERENCE)
    print(f"GeoNames RU: {len(canonical)} канонических ключей, {len(index)} ключей с вариантами.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Собрать справочник из двух выгрузок GeoNames RU.")
    parser.add_argument("places_archive", type=Path)
    parser.add_argument("names_archive", type=Path)
    args = parser.parse_args()
    build_reference(args.places_archive, args.names_archive)
