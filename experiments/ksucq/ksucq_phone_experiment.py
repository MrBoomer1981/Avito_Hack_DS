"""Проверка одного нового признака для модели Авито команды «фИнИкИ».

Запуск из корня Avito_Hack_DS:
    python3 ksucq_phone_experiment.py --repeats 1
    python3 ksucq_phone_experiment.py --repeats 10

Ничего не меняет в ML/ и не отправляет в GitHub.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "ML/models/team/avito_team_model_26_74"
BUNDLE = ROOT / "ML/models/team/avito_team_bundle"
LISTINGS = ROOT / "DS/Shubin's_workspace/cleaned_data/parquet/listings.parquet"
WEAK_RULES = {
    "Продал на Авито": 1,
    "Продал в другом месте": 0,
    "Передумал продавать": 0,
    "Другая причина": 0,
}
EXPECTED_SEED42_SCORE = 27.940397084123454


def load_module(path):
    spec = importlib.util.spec_from_file_location("avito_baseline_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Не удалось загрузить {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first_answer(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    result = json.loads(raw) if isinstance(raw, str) else raw
    return result[0].get("answer") if result else None


def get_data(base_fields):
    feat = pd.DataFrame(pl.read_parquet(PACKAGE / "features.parquet").to_dict(as_series=False))
    cols = [
        "listing_id", "seller_id", "is_deal", "surveys_json",
        "category", "category_filled_from_title", "phone_views_total",
    ]
    listing = pd.DataFrame(pl.read_parquet(LISTINGS, columns=cols).to_dict(as_series=False))
    feat["listing_id"] = pd.to_numeric(feat["listing_id"], errors="raise").astype("int64")
    listing["listing_id"] = pd.to_numeric(listing["listing_id"], errors="raise").astype("int64")

    if feat.listing_id.duplicated().any() or listing.listing_id.duplicated().any():
        raise ValueError("В таблицах обнаружены повторяющиеся listing_id")
    if len(feat) != 15274 or len(listing) != 15274:
        raise ValueError(f"Ожидалось 15 274 объявления: features={len(feat)}, listings={len(listing)}")

    all_data = feat.merge(listing, on="listing_id", validate="one_to_one")
    if len(all_data) != 15274:
        raise ValueError("После объединения потерялись объявления")
    if set(base_fields) - set(all_data.columns):
        raise ValueError(f"В features.parquet нет столбцов: {set(base_fields) - set(all_data.columns)}")

    all_data["survey_answer_raw"] = all_data.surveys_json.map(first_answer)
    all_data["weak_label"] = all_data.survey_answer_raw.map(WEAK_RULES)
    all_data["has_phone_view"] = (all_data.phone_views_total.fillna(0) > 0).astype("int8")
    all_data["category"] = all_data["category"].mask(all_data.category_filled_from_title.eq(1))
    all_data = all_data.sort_values("listing_id").reset_index(drop=True)

    gold = all_data.loc[all_data.is_deal.notna()].copy().reset_index(drop=True)
    weak = all_data.loc[all_data.is_deal.isna() & all_data.weak_label.notna()].copy().reset_index(drop=True)
    if len(gold) != 300 or len(weak) != 5827:
        raise ValueError(f"Неожиданные размеры обучающих данных: gold={len(gold)}, weak={len(weak)}")
    if gold.seller_id.isna().any() or weak.seller_id.isna().any():
        raise ValueError("Обнаружены продавцы без seller_id")
    if int(gold.is_deal.sum()) != 116:
        raise ValueError("Число подтверждённых сделок должно быть 116")
    return gold, weak


def grouped(ids, truth, groups, n_folds, seed):
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in splitter.split(ids, truth[ids], groups[ids]):
        yield ids[tr], ids[te]


def evaluate_model(team, gold, weak, fields, seed):
    """Вложенная групповая валидация, как в optimize_teacher.py."""
    truth = gold.is_deal.to_numpy(dtype=int)
    groups = gold.seller_id.to_numpy()
    ids = np.arange(len(gold))
    category_masks = np.vstack([
        gold.category.eq(cat).to_numpy(dtype=int)
        for cat in sorted(gold.category.dropna().unique())
    ])
    teacher_fields = [x for x in fields if x != "answer"]
    train_X = gold[fields]
    weak_X = weak[teacher_fields]
    weak_y = weak.weak_label.to_numpy(dtype=int)
    weak_sellers = weak.seller_id.to_numpy()
    thresholds = np.array(team.THRESHOLDS)

    def estimate(train, test, additionally_held_sellers=()):
        exclude = np.concatenate([
            np.asarray(additionally_held_sellers, dtype=groups.dtype), groups[test]
        ])
        allowed = ~np.isin(weak_sellers, exclude)
        teacher = team.build_model(teacher_fields)
        teacher.fit(weak_X.iloc[allowed], weak_y[allowed])

        indices = np.concatenate([train, test])
        scores = teacher.decision_function(train_X.iloc[indices][teacher_fields])
        data = train_X.iloc[indices].copy()
        missing = data["answer"].eq("Нет данных").to_numpy()
        data["weak_without"] = scores * missing
        data["weak_with"] = scores * ~missing
        student = team.build_model(data.columns)
        student.fit(data.iloc[:len(train)], truth[train])
        return student.predict_proba(data.iloc[len(train):])[:, 1]

    oof_probability = np.empty(len(gold), dtype=float)
    oof_prediction = np.empty(len(gold), dtype=bool)
    for fold_number, (train, test) in enumerate(grouped(ids, truth, groups, 5, seed), 1):
        inner = np.empty(len(gold), dtype=float)
        for fit, held in grouped(train, truth, groups, 3, seed):
            inner[held] = estimate(fit, held, additionally_held_sellers=groups[test])
        candidates = inner[train][None, :] >= thresholds[:, None]
        scores = team.metrics(truth[train], candidates, category_masks[:, train])[:, 2]
        threshold = thresholds[scores.argmax()]
        probabilities = estimate(train, test)
        oof_probability[test] = probabilities
        oof_prediction[test] = probabilities >= threshold
        print(f"    Фолд {fold_number}/5 завершён, порог={threshold:.2f}", flush=True)

    f1, mae, score = team.metrics(truth, oof_prediction, category_masks)[0]
    return {
        "f1": float(f1),
        "mae": float(mae),
        "score": float(score),
        "probability": oof_probability,
        "prediction": oof_prediction.astype(int),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1, help="Число seed: 1 для проверки, затем 10")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats: от 1 до 20")

    for required in (LISTINGS, PACKAGE / "features.parquet", PACKAGE / "metrics.json", BUNDLE / "run_model.py"):
        if not required.is_file():
            parser.error(f"Не найден файл: {required}")

    team = load_module(BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    base_fields = config["base_features"]
    gold, weak = get_data(base_fields)
    print(f"Данные: {len(gold)} подтверждённых меток; {len(weak)} слабых меток")
    print("Проверяем: исходная модель VS модель с has_phone_view")
    results = []

    for seed in range(42, 42 + args.repeats):
        print(f"\nseed={seed} — исходная модель:", flush=True)
        baseline = evaluate_model(team, gold, weak, base_fields, seed)
        print(f"seed={seed} — с новым признаком:", flush=True)
        experimental = evaluate_model(team, gold, weak, [*base_fields, "has_phone_view"], seed)
        results.append((baseline, experimental))
        print(f"seed={seed}: baseline={baseline['score']:.4f}, new={experimental['score']:.4f}, "
              f"delta={experimental['score']-baseline['score']:+.4f}", flush=True)

        if seed == 42:
            if abs(baseline["score"] - EXPECTED_SEED42_SCORE) > 0.02:
                print("\nВНИМАНИЕ: исходный score НЕ совпал с 27.9404! "
                      "Не интерпретируйте новый score, пока не выясним причину.", flush=True)
            else:
                print("Контрольный score=27.9404 воспроизведён!", flush=True)

            original = pd.read_csv(PACKAGE / "oof_seed42.csv")
            joined = original.set_index("listing_id").loc[gold.listing_id]
            exact = np.allclose(joined.deal_probability.to_numpy(), baseline["probability"], atol=1e-6)
            decisions_match = np.array_equal(joined.is_deal.to_numpy(), baseline["prediction"])
            print(f"Совпадение вероятностей с oof_seed42.csv: {exact}")
            print(f"Совпадение бинарных ответов: {decisions_match}")
            if not exact or not decisions_match:
                print("ВНИМАНИЕ: нужно разобраться с разницей до оценки улучшения.")

            out = pd.DataFrame({
                "listing_id": gold.listing_id,
                "seller_type": gold.seller_type_close_type,
                "category": gold.category,
                "phone_views_total": gold.phone_views_total,
                "has_phone_view": gold.has_phone_view,
                "true_label": gold.is_deal.astype(int),
                "baseline_probability": baseline["probability"],
                "baseline_prediction": baseline["prediction"],
                "new_probability": experimental["probability"],
                "new_prediction": experimental["prediction"],
            })
            out["baseline_error"] = out.baseline_prediction.ne(out.true_label)
            out["new_error"] = out.new_prediction.ne(out.true_label)
            output = ROOT / "ksucq_phone_seed42.csv"
            out.to_csv(output, index=False)
            print(f"Сохранила подробное сравнение: {output.name}")
            print(f"Исправлено ошибок: {int((out.baseline_error & ~out.new_error).sum())}; "
                  f"появилось новых: {int((~out.baseline_error & out.new_error).sum())}")

    avg_old = float(np.mean([x[0]["score"] for x in results]))
    avg_new = float(np.mean([x[1]["score"] for x in results]))
    print("\n========== ИТОГ ==========")
    print(f"Средний score по {args.repeats} seed: baseline={avg_old:.4f}/30 "
          f"new={avg_new:.4f}/30  delta={avg_new-avg_old:+.4f}")
    print("Это ЛОКАЛЬНАЯ оценка, а не результат на лидерборде.")


if __name__ == "__main__":
    main()
