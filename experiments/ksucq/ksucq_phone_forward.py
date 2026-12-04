"""Временная проверка команды «фИнИкИ»: обычная модель против has_phone_view.

Запуск из корня Avito_Hack_DS:
    python3 ksucq_phone_forward.py

Сравниваем два варианта на ОДНИХ И ТЕХ ЖЕ 150 поздних объявлениях.
Для каждого из трех временных окон обучаемся только на более ранних
проверенных объявлениях. Слабые метки учителя тоже ограничены датой.
Не изменяет готовую модель, репозиторий и исходные данные.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import ksucq_phone_experiment as phone

OUT = phone.ROOT / "ksucq_phone_forward_3x50.csv"
EXPECTED_REFERENCE = 18.095366792441958
BLOCK_SIZE = 50
LATE_START = 150
SEED = 42


def add_dates(gold, weak):
    """Те же даты закрытия, что используются в исходной временной проверке."""
    columns = ["listing_id", "closed_at"]
    source = pd.DataFrame(pl.read_parquet(phone.LISTINGS, columns=columns).to_dict(as_series=False))
    source["listing_id"] = pd.to_numeric(source["listing_id"], errors="raise").astype("int64")
    source["closed_at"] = pd.to_datetime(source["closed_at"], errors="raise")
    if source["listing_id"].duplicated().any():
        raise ValueError("Повторяющиеся listing_id в listings.parquet")
    lookup = source.set_index("listing_id")["closed_at"]
    for frame in (gold, weak):
        frame["closed_at"] = pd.to_datetime(frame["listing_id"].map(lookup), errors="raise")
        if frame["closed_at"].isna().any():
            raise ValueError("Не у всех объявлений есть дата закрытия")


def chronological_windows(dates, sellers):
    """Повторяет выбор окон 3x50 из compare_forward.py."""
    ordered_dates = np.sort(dates)
    late_ids = np.flatnonzero(dates >= ordered_dates[LATE_START])
    if len(late_ids) != 150:
        raise ValueError(f"Ожидалось 150 поздних объявлений, получено {len(late_ids)}")
    result = []
    for start in range(LATE_START, len(dates), BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, len(dates))
        boundary = ordered_dates[start]
        mask = dates >= boundary
        if stop < len(dates):
            mask &= dates < ordered_dates[stop]
        test = np.flatnonzero(mask)
        train = np.flatnonzero((dates < boundary) & ~np.isin(sellers, sellers[test]))
        slots = np.searchsorted(late_ids, test)
        if not len(test) or not np.array_equal(late_ids[slots], test):
            raise ValueError("Неверно выделено временное окно")
        if not (dates[train].max() < dates[test].min()):
            raise ValueError("Даты обучения пересекаются с тестом")
        if np.intersect1d(sellers[train], sellers[test]).size:
            raise ValueError("Продавцы обучения пересекаются с тестом")
        result.append((train, test, slots))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([slots for _, _, slots in result])),
        np.arange(len(late_ids)),
    )
    return late_ids, result


def model_on_windows(team, gold, weak, fields, windows, late_ids):
    """Повторяем логику обучения учителя и студента с временным ограничением."""
    truth = gold["is_deal"].to_numpy(dtype=int)
    sellers = gold["seller_id"].to_numpy()
    gold_dates = gold["closed_at"].to_numpy()
    weak_dates = weak["closed_at"].to_numpy()
    weak_sellers = weak["seller_id"].to_numpy()
    weak_y = weak["weak_label"].to_numpy(dtype=int)
    categories = sorted(gold["category"].dropna().unique())
    masks = np.vstack([gold["category"].eq(c).to_numpy(dtype=int) for c in categories])
    threshold_grid = np.asarray(team.THRESHOLDS)
    teacher_fields = [x for x in fields if x != "answer"]
    gold_x, weak_x = gold[fields], weak[teacher_fields]

    def estimate(train, test, cutoff, additional_sellers=()):
        excluded = np.concatenate([
            np.asarray(additional_sellers, dtype=sellers.dtype),
            sellers[test],
        ])
        allowed = (weak_dates < cutoff) & ~np.isin(weak_sellers, excluded)
        if not np.any(allowed):
            raise ValueError("Не осталось слабых меток для учителя")
        teacher = team.build_model(teacher_fields)
        teacher.fit(weak_x.iloc[allowed], weak_y[allowed])

        indices = np.concatenate([train, test])
        frame = gold_x.iloc[indices].copy()
        teacher_score = teacher.decision_function(frame[teacher_fields])
        no_survey = frame["answer"].eq("Нет данных").to_numpy()
        frame["weak_without"] = teacher_score * no_survey
        frame["weak_with"] = teacher_score * ~no_survey
        student = team.build_model(frame.columns)
        student.fit(frame.iloc[:len(train)], truth[train])
        return student.predict_proba(frame.iloc[len(train):])[:, 1]

    probability = np.empty(len(late_ids), dtype=float)
    prediction = np.empty(len(late_ids), dtype=bool)
    selected_threshold = np.empty(len(late_ids), dtype=float)
    for index, (train, test, slots) in enumerate(windows, start=1):
        cutoff = gold_dates[test].min()
        inner = np.empty(len(gold), dtype=float)
        for fit, held in phone.grouped(train, truth, sellers, 3, SEED):
            inner[held] = estimate(fit, held, cutoff, additional_sellers=sellers[test])
        trial_predictions = inner[train][None, :] >= threshold_grid[:, None]
        scores = team.metrics(truth[train], trial_predictions, masks[:, train])[:, 2]
        threshold = float(threshold_grid[scores.argmax()])
        probabilities = estimate(train, test, cutoff)
        probability[slots] = probabilities
        prediction[slots] = probabilities >= threshold
        selected_threshold[slots] = threshold
        print(f"    Окно {index}/3: обучение {len(train)}, проверка {len(test)}, "
              f"порог {threshold:.2f}", flush=True)

    y_late, masks_late = truth[late_ids], masks[:, late_ids]
    f1, mae, score = team.metrics(y_late, prediction, masks_late)[0]
    return {
        "f1": float(f1), "mae": float(mae), "score": float(score),
        "probability": probability, "prediction": prediction.astype(int),
        "threshold": selected_threshold,
    }


def main():
    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    fields = config["base_features"]
    gold, weak = phone.get_data(fields)  # тот же проверенный код, что дал 27.9404
    add_dates(gold, weak)

    dates = gold["closed_at"].to_numpy()
    sellers = gold["seller_id"].to_numpy()
    late_ids, windows = chronological_windows(dates, sellers)
    print("Проверка 3x50: те же 150 поздних объявлений, обучаемся только на прошлом")
    print("Исходная модель:", flush=True)
    baseline = model_on_windows(team, gold, weak, fields, windows, late_ids)
    print("Модель + has_phone_view:", flush=True)
    candidate = model_on_windows(team, gold, weak, [*fields, "has_phone_view"], windows, late_ids)

    print("\n========== РЕЗУЛЬТАТ 3x50 ==========")
    for name, result in (("baseline", baseline), ("has_phone_view", candidate)):
        print(f"{name}: score={result['score']:.4f}/30 "
              f"F1={result['f1']:.4f} CatShareMAE={result['mae']*100:.2f} п.п.")
    print(f"Изменение: {candidate['score'] - baseline['score']:+.4f} балла")

    if abs(baseline["score"] - EXPECTED_REFERENCE) < 0.0001:
        print("КОНТРОЛЬ ПРОЙДЕН: baseline совпал с исходной временной проверкой (18.0954).")
    else:
        print("ВНИМАНИЕ: baseline НЕ совпал с 18.0954! Пока не делаем выводов "
              "о полезности признака; пришлите полный вывод.")

    subset = gold.iloc[late_ids].reset_index(drop=True)
    result = pd.DataFrame({
        "listing_id": subset["listing_id"],
        "closed_at": subset["closed_at"],
        "seller_id": subset["seller_id"],
        "category": subset["category"],
        "phone_views_total": subset["phone_views_total"],
        "has_phone_view": subset["has_phone_view"],
        "true_label": subset["is_deal"].astype(int),
        "baseline_probability": baseline["probability"],
        "baseline_threshold": baseline["threshold"],
        "baseline_prediction": baseline["prediction"],
        "new_probability": candidate["probability"],
        "new_threshold": candidate["threshold"],
        "new_prediction": candidate["prediction"],
    })
    result["baseline_error"] = result["baseline_prediction"].ne(result["true_label"])
    result["new_error"] = result["new_prediction"].ne(result["true_label"])
    result.to_csv(OUT, index=False)
    corrected = int((result["baseline_error"] & ~result["new_error"]).sum())
    introduced = int((~result["baseline_error"] & result["new_error"]).sum())
    print(f"Исправлено ошибок: {corrected}; новых ошибок: {introduced}")
    print(f"Подробные прогнозы: {OUT.name}")
    print("Это локальная временная проверка, а НЕ балл официального лидерборда.")


if __name__ == "__main__":
    main()
