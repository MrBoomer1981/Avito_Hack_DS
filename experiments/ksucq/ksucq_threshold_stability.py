"""Эксперимент №4: устойчивость порога без подгонки по поздним меткам.

Запуск из корня Avito_Hack_DS, рядом с тремя предыдущими скриптами:
    python3 ksucq_threshold_stability.py --repeats 1 --window 50
    python3 ksucq_threshold_stability.py --repeats 10 --window 30

Для общей модели и смеси 75/25 сравниваем заранее заданные правила:
    nested    — прежний порог, подобранный на трёх внутренних фолдах;
    halfway   — порог на полпути между nested и 0.50;
    fixed050  — фиксированный порог 0.50.

Никаких порогов по ответам внешней/поздней проверки не подбираем.
Одни и те же объявления в пяти внешних фолдах и трёх внутренних.
Контроль исходной модели должен совпасть с результатом команды.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ksucq_phone_experiment as phone
import ksucq_phone_forward as forward
from ksucq_survey_specialists import Experiment

ROOT = Path(__file__).resolve().parent
ARCHS = ("baseline", "blend25")
RULES = ("nested", "halfway", "fixed050")
EXPECTED_RANDOM = 27.940397084123454
EXPECTED_FORWARD_50 = 18.095366792441958


def methods(name, p, nested):
    return {
        f"{name}__nested": (p, nested),
        f"{name}__halfway": (p, (nested + 0.5) / 2),
        f"{name}__fixed050": (p, 0.5),
    }


def one_fold(exp, train, test, seed, cutoff=None):
    """Вычисляет внутренние вероятности и прогнозирует только отложенный test."""
    inner = {name: np.empty(len(exp.truth), dtype=float) for name in ARCHS}
    for fit, val in phone.grouped(train, exp.truth, exp.sellers, 3, seed):
        p = exp.predict(
            fit, val,
            additionally_excluded_sellers=exp.sellers[test],
            cutoff=cutoff,
        )
        for name in ARCHS:
            inner[name][val] = p[name]

    outer = exp.predict(train, test, cutoff=cutoff)
    results = {}
    for name in ARCHS:
        trial = inner[name][train][None, :] >= exp.threshold_grid[:, None]
        scores = exp.team.metrics(exp.truth[train], trial, exp.masks[:, train])[:, 2]
        threshold = float(exp.threshold_grid[int(np.argmax(scores))])
        for label, (prob, bound) in methods(name, outer[name], threshold).items():
            results[label] = (prob, np.asarray(prob >= bound, dtype=bool), float(bound))
    return results


def make_storage(n):
    return {
        f"{name}__{rule}": (
            np.empty(n, dtype=float), np.empty(n, dtype=bool), np.empty(n, dtype=float)
        )
        for name in ARCHS for rule in RULES
    }


def assess(exp, ids, store):
    rows = []
    for name, (_, pred, _) in store.items():
        f1, mae, score = exp.team.metrics(exp.truth[ids], pred, exp.masks[:, ids])[0]
        mask = exp.no_survey[ids]
        y = exp.truth[ids][mask]
        q = pred[mask]
        tp = np.count_nonzero((y == 1) & q)
        fp = np.count_nonzero((y == 0) & q)
        fn = np.count_nonzero((y == 1) & ~q)
        rows.append(dict(
            model=name, score=float(score), f1=float(f1),
            cat_share_mae=float(mae), errors=int(np.count_nonzero(exp.truth[ids] != pred)),
            without_survey_f1=float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0,
        ))
    return rows


def record_predictions(exp, ids, store, filename):
    output = pd.DataFrame({
        "listing_id": exp.gold.listing_id.iloc[ids].to_numpy(),
        "true_label": exp.truth[ids],
        "has_survey": (~exp.no_survey[ids]).astype(int),
    })
    for name, (prob, pred, t) in store.items():
        output[f"{name}_probability"] = prob
        output[f"{name}_threshold"] = t
        output[f"{name}_prediction"] = pred.astype(int)
    output.to_csv(ROOT / filename, index=False)
    print("Прогнозы:", filename, flush=True)


def chronological_windows(dates, sellers, size):
    if size < 10 or size > 150:
        raise ValueError("Размер окна должен быть от 10 до 150")
    sorted_dates = np.sort(dates)
    late_ids = np.flatnonzero(dates >= sorted_dates[150])
    if len(late_ids) != 150:
        raise ValueError("Ожидалось ровно 150 поздних объявлений")
    blocks = []
    for start in range(150, len(dates), size):
        stop = min(start + size, len(dates))
        boundary = sorted_dates[start]
        chosen = dates >= boundary
        if stop < len(dates):
            chosen &= dates < sorted_dates[stop]
        test = np.flatnonzero(chosen)
        train = np.flatnonzero((dates < boundary) & ~np.isin(sellers, sellers[test]))
        slots = np.searchsorted(late_ids, test)
        if not len(test) or not np.array_equal(late_ids[slots], test):
            raise ValueError("Ошибка индексации временных окон")
        if not len(train) or dates[train].max() >= dates[test].min():
            raise ValueError("Пересечение дат обучения и проверки")
        if np.intersect1d(sellers[train], sellers[test]).size:
            raise ValueError("Пересечение продавцов обучения и проверки")
        blocks.append((train, test, slots))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([slots for _, _, slots in blocks])),
        np.arange(len(late_ids)),
    )
    return late_ids, blocks


def run_random(exp, repeats):
    records = []
    for seed in range(42, 42 + repeats):
        stored = make_storage(len(exp.truth))
        ids = np.arange(len(exp.truth))
        folds = list(phone.grouped(ids, exp.truth, exp.sellers, 5, seed))
        for index, (train, test) in enumerate(folds, start=1):
            result = one_fold(exp, train, test, seed)
            for name, (p, pred, t) in result.items():
                stored[name][0][test] = p
                stored[name][1][test] = pred
                stored[name][2][test] = t
            print(f"seed {seed}: фолд {index}/5", flush=True)
        stats = assess(exp, ids, stored)
        control = next(row["score"] for row in stats if row["model"] == "baseline__nested")
        if seed == 42 and not np.isclose(control, EXPECTED_RANDOM, atol=1e-4):
            raise RuntimeError(f"Случайный контроль не совпал: {control:.6f}")
        for row in stats:
            records.append({"seed": seed, **row})
        print(f"seed {seed}: контроль {control:.4f}", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(ROOT / "ksucq_thresholds_random.csv", index=False)
    print("\nСРЕДНЕЕ НА СЛУЧАЙНЫХ РАЗБИЕНИЯХ")
    print(df.groupby("model")[["score", "f1", "cat_share_mae", "without_survey_f1"]].mean().round(4).to_string())
    return df


def run_forward(exp, window):
    exp.set_dates()
    ids, blocks = chronological_windows(exp.gold_dates, exp.sellers, window)
    stored = make_storage(len(ids))
    for index, (train, test, slots) in enumerate(blocks, start=1):
        cutoff = exp.gold_dates[test].min()
        outcomes = one_fold(exp, train, test, seed=42, cutoff=cutoff)
        for name, (p, pred, t) in outcomes.items():
            stored[name][0][slots] = p
            stored[name][1][slots] = pred
            stored[name][2][slots] = t
        print(f"Окно {index}/{len(blocks)}: train={len(train)}, test={len(test)}", flush=True)
    stats = pd.DataFrame(assess(exp, ids, stored))
    control = float(stats.loc[stats.model.eq("baseline__nested"), "score"].iloc[0])
    if window == 50 and not np.isclose(control, EXPECTED_FORWARD_50, atol=1e-4):
        raise RuntimeError(f"Временной контроль не совпал: {control:.6f}")
    filename = f"ksucq_thresholds_forward_{window}.csv"
    record_predictions(exp, ids, stored, filename)
    stats.to_csv(ROOT / f"ksucq_thresholds_forward_summary_{window}.csv", index=False)
    print(f"\nВРЕМЕННАЯ ПРОВЕРКА: {len(blocks)} окон по {window}")
    print(stats[["model", "score", "f1", "cat_share_mae", "errors", "without_survey_f1"]].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats должен быть от 1 до 20")
    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    fields = config["base_features"]
    gold, weak = phone.get_data(fields)
    exp = Experiment(team, gold, weak, fields)
    print("Сравниваем baseline и blend25: исходный / середина к 0.5 / фиксированный 0.5")
    run_random(exp, args.repeats)
    run_forward(exp, args.window)
    print("\nЛокальные оценки. Скрытый лидерборд и модель команды не менялись.")


if __name__ == "__main__":
    main()
