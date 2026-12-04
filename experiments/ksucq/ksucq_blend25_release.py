"""Сборка Blend25 для Авито: отдельная модель, submission.csv и доли по категориям.

Запуск из корня Avito_Hack_DS:
    python3 experiments/ksucq/ksucq_blend25_release.py

Берёт те же признаки и модели, что ksucq_survey_specialists.py.
Не изменяет ML/, исходные данные и командную модель.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

import ksucq_phone_experiment as phone
from ksucq_survey_specialists import Experiment

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "blend25_release"
MISSING = "Нет данных"
CATEGORICAL = {"answer", "close_type", "seller_type_close_type", "chat_depth_state"}
EXPECTED_ROWS = 15274


def prepared_features(frame, fields):
    """Те же входные преобразования, что в source/predict.py команды."""
    base = frame[list(fields)].copy()
    for col in fields:
        if col in CATEGORICAL:
            strings = base[col].astype("string")
            base[col] = strings.mask(strings.eq("")).fillna(MISSING).astype(str)
        else:
            base[col] = pd.to_numeric(base[col], errors="raise")
    return base


def add_teacher_signal(base, teacher, teacher_fields):
    """Два сигнала учителя: отдельно с опросом и без него."""
    logit = teacher.decision_function(base[teacher_fields])
    missing = base["answer"].eq(MISSING).to_numpy()
    return base.assign(weak_without=logit * missing, weak_with=logit * ~missing)


def choose_threshold(team, gold, weak, fields):
    """Подбор финального порога на OOF (3 группы продавцов, seed=42).

    Это обучение порога, НЕ независимая оценка качества. Независимые
    оценки Blend25 уже получены в ksucq_survey_specialists.py.
    """
    experiment = Experiment(team, gold, weak, fields)
    y = experiment.truth
    sellers = experiment.sellers
    rows = np.arange(len(gold))
    oof = np.full(len(gold), np.nan)
    for i, (train, test) in enumerate(phone.grouped(rows, y, sellers, 3, 42), 1):
        probs = experiment.predict(train, test)["blend25"]
        oof[test] = probs
        print(f"  OOF для порога: фолд {i}/3 завершён", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("Неполные OOF-прогнозы для выбора порога")
    thresholds = np.asarray(team.THRESHOLDS)
    predicted = oof[None, :] >= thresholds[:, None]
    scores = team.metrics(y, predicted, experiment.masks)[:, 2]
    selected = float(thresholds[int(np.argmax(scores))])
    print(f"Выбран порог {selected:.2f} по OOF; это не итоговая оценка на скрытых данных")
    return selected


def make_final_predictions(team, gold, weak, catalog, fields, threshold):
    """Финально обучаем учителя, общую модель и двух специалистов."""
    teacher_fields = [c for c in fields if c != "answer"]
    weak_x = prepared_features(weak, teacher_fields)
    gold_x = prepared_features(gold, fields)
    catalog_x = prepared_features(catalog, fields)
    y = gold["is_deal"].to_numpy(dtype=int)

    teacher = team.build_model(teacher_fields)
    teacher.fit(weak_x, weak["weak_label"].to_numpy(dtype=int))

    gold_student_x = add_teacher_signal(gold_x, teacher, teacher_fields)
    catalog_student_x = add_teacher_signal(catalog_x, teacher, teacher_fields)

    common = team.build_model(gold_student_x.columns)
    common.fit(gold_student_x, y)
    p_common = common.predict_proba(catalog_student_x)[:, 1]
    p_special = p_common.copy()

    no_survey_train = gold_x["answer"].eq(MISSING).to_numpy()
    no_survey_catalog = catalog_x["answer"].eq(MISSING).to_numpy()
    for no_survey in (False, True):
        idx_train = np.flatnonzero(no_survey_train == no_survey)
        idx_catalog = np.flatnonzero(no_survey_catalog == no_survey)
        branch = "без опроса" if no_survey else "с опросом"
        if len(idx_train) < 12 or len(np.unique(y[idx_train])) < 2:
            print(f"  {branch}: мало меток, используем общую модель", flush=True)
            continue
        specialist = team.build_model(gold_student_x.columns)
        specialist.fit(gold_student_x.iloc[idx_train], y[idx_train])
        p_special[idx_catalog] = specialist.predict_proba(
            catalog_student_x.iloc[idx_catalog]
        )[:, 1]
        print(f"  {branch}: обучающих {len(idx_train)}, прогнозов {len(idx_catalog)}",
              flush=True)

    p_blend = 0.75 * p_common + 0.25 * p_special
    result = pd.DataFrame({
        "listing_id": catalog["listing_id"].to_numpy(),
        "is_deal": (p_blend >= threshold).astype("int8"),
    })
    audit = pd.DataFrame({
        "listing_id": result["listing_id"],
        "baseline_probability": p_common,
        "specialist_probability": p_special,
        "blend25_probability": p_blend,
    })
    return result, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Задать порог вручную; по умолчанию подбирается на 3-fold OOF")
    args = parser.parse_args()
    if args.threshold is not None and not 0 < args.threshold < 1:
        parser.error("--threshold должен быть между 0 и 1")

    required = [
        phone.PACKAGE / "metrics.json",
        phone.PACKAGE / "features.parquet",
        phone.BUNDLE / "run_model.py",
        phone.LISTINGS,
    ]
    for path in required:
        if not path.is_file():
            parser.error(f"Нет нужного файла: {path}")

    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    fields = config["base_features"]
    gold, weak = phone.get_data(fields)
    print(f"Данные: {len(gold)} подтверждённых, {len(weak)} слабых меток", flush=True)

    catalog = pd.DataFrame(
        pl.read_parquet(phone.PACKAGE / "features.parquet").to_dict(as_series=False)
    )
    catalog["listing_id"] = pd.to_numeric(
        catalog["listing_id"], errors="raise"
    ).astype("int64")
    if len(catalog) != EXPECTED_ROWS or not catalog["listing_id"].is_unique:
        raise RuntimeError("Ошибка числа объявлений или повторные listing_id")
    if set(gold["listing_id"]) - set(catalog["listing_id"]):
        raise RuntimeError("В витрине нет некоторых подтверждённых объявлений")

    threshold = (
        choose_threshold(team, gold, weak, fields)
        if args.threshold is None else float(args.threshold)
    )
    predictions, audit = make_final_predictions(
        team, gold, weak, catalog, fields, threshold
    )
    if list(predictions.columns) != ["listing_id", "is_deal"]:
        raise RuntimeError("Неправильные колонки submission.csv")
    if not predictions["is_deal"].isin([0, 1]).all():
        raise RuntimeError("Прогноз содержит значения, отличные от 0 и 1")

    listings = pd.DataFrame(
        pl.read_parquet(phone.LISTINGS, columns=["listing_id", "category"])
        .to_dict(as_series=False)
    )
    listings["listing_id"] = pd.to_numeric(
        listings["listing_id"], errors="raise"
    ).astype("int64")
    if (len(listings) != EXPECTED_ROWS
        or not listings["listing_id"].is_unique
        or set(listings["listing_id"]) != set(predictions["listing_id"])):
        raise RuntimeError("submission.csv не совпадает со списком всех объявлений")

    share_frame = predictions.merge(listings, on="listing_id", validate="one_to_one")
    category_shares = (
        share_frame.groupby("category", dropna=False)["is_deal"]
        .agg(n="size", predicted_deal_share="mean")
        .reset_index()
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = OUT_DIR / "submission.csv"
    predictions.to_csv(submission_path, index=False)
    audit.to_csv(OUT_DIR / "blend25_probabilities.csv", index=False)
    category_shares.to_csv(OUT_DIR / "category_shares.csv", index=False)
    report = {
        "variant": "Blend25: 0.75 * baseline + 0.25 * specialist",
        "threshold": threshold,
        "catalog_rows": int(len(predictions)),
        "gold_rows": int(len(gold)),
        "weak_rows": int(len(weak)),
        "predicted_deals": int(predictions["is_deal"].sum()),
        "note": "Прогнозы на всех объявлениях. Не является независимой оценкой качества.",
    }
    (OUT_DIR / "release_info.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n========== BLEND25: ФИНАЛЬНАЯ ВЫГРУЗКА ==========")
    print(f"Порог: {threshold:.2f}")
    print(f"Объявлений: {len(predictions)}; предсказано сделок: {report['predicted_deals']}")
    print("Формат проверен: уникальные ID, ровно listing_id,is_deal, только 0/1")
    print(f"Для сдачи: {submission_path.resolve()}")
    print(f"Доли по категориям: {(OUT_DIR / 'category_shares.csv').resolve()}")
    print("Это подготовка submission.csv, а не официальная отправка или балл.")


if __name__ == "__main__":
    main()
