"""Эксперимент №5: ансамбль из 5 разных классификаторов для кейса Авито.

Скопировать в корень Avito_Hack_DS рядом с ksucq_phone_experiment.py,
ksucq_phone_forward.py и ksucq_survey_specialists.py.

Проверка:
    python3 ksucq_multi_ensemble.py --repeats 1
    python3 ksucq_multi_ensemble.py --repeats 10

Дополнительная временная диагностика (НЕ независимый тест):
    python3 ksucq_multi_ensemble.py --repeats 1 --temporal

НЕ изменяет ML/, данные, обученную модель или Git. Модели и веса
ансамбля определены заранее; пороги выбираются только внутренними
обучающими фолдами, а не внешними/поздними метками.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import ksucq_phone_experiment as phone
import ksucq_phone_forward as forward
from ksucq_survey_specialists import Experiment

ROOT = Path(__file__).resolve().parent
NAMES = ("baseline", "specialists", "blend25", "l2", "forest", "extra", "ensemble5")
EXPECTED_RANDOM = 27.940397084123454
EXPECTED_FORWARD = 18.095366792441958
MISSING = "Нет данных"

# Веса зафиксированы до эксперимента, менять их после просмотра
# результатов на этих 300 объявлениях нельзя без новой независимой проверки.
WEIGHTS = {
    "baseline": 0.40,
    "specialists": 0.15,
    "l2": 0.20,
    "forest": 0.15,
    "extra": 0.10,
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-12


class MultiModelExperiment(Experiment):
    def predict(self, train, test, additionally_excluded_sellers=(), cutoff=None):
        """Учитель один на все модели одного фолда; тестовые метки скрыты."""
        excluded = np.concatenate([
            np.asarray(additionally_excluded_sellers, dtype=self.sellers.dtype),
            self.sellers[test],
        ])
        allowed = ~np.isin(self.weak_sellers, excluded)
        if cutoff is not None:
            if self.weak_dates is None:
                raise RuntimeError("Перед временной проверкой загрузите даты")
            allowed &= self.weak_dates < cutoff
        if not np.any(allowed):
            raise RuntimeError("Нет разрешённых слабых меток для учителя")

        teacher = self.team.build_model(self.teacher_fields)
        teacher.fit(self.weak_x.iloc[allowed], self.weak_labels[allowed])

        ids = np.concatenate([train, test])
        n_train = len(train)
        x = self.x.iloc[ids].copy()
        teacher_score = teacher.decision_function(x[self.teacher_fields])
        missing = x["answer"].eq(MISSING).to_numpy()
        x["weak_without"] = teacher_score * missing
        x["weak_with"] = teacher_score * ~missing
        x_train, x_test = x.iloc[:n_train], x.iloc[n_train:]
        y_train = self.truth[train]

        # ИСХОДНАЯ модель команды, без каких-либо изменений.
        baseline = self.team.build_model(x.columns)
        baseline.fit(x_train, y_train)
        p_base = baseline.predict_proba(x_test)[:, 1]
        p_special = p_base.copy()

        # Два классификатора по наличию опроса (прошлый эксперимент).
        train_no = self.no_survey[train]
        test_no = self.no_survey[test]
        for branch in (False, True):
            subset_train = np.flatnonzero(train_no == branch)
            subset_test = np.flatnonzero(test_no == branch)
            if not len(subset_test):
                continue
            ys = y_train[subset_train]
            if len(subset_train) < 12 or np.unique(ys).size < 2:
                continue
            model = self.team.build_model(x.columns)
            model.fit(x_train.iloc[subset_train], ys)
            p_special[subset_test] = model.predict_proba(
                x_test.iloc[subset_test]
            )[:, 1]

        # Остальные модели используют абсолютно те же учительские признаки
        # и не видят дополнительных размеченных ответов.
        def another_classifier(label, classifier):
            model = self.team.build_model(x.columns)
            model.steps[-1] = (label, classifier)
            model.fit(x_train, y_train)
            return model.predict_proba(x_test)[:, 1]

        p_l2 = another_classifier(
            "logisticregression",
            LogisticRegression(C=1.0, penalty="l2", solver="liblinear",
                               max_iter=2000, random_state=42),
        )
        p_forest = another_classifier(
            "randomforestclassifier",
            RandomForestClassifier(
                n_estimators=80, min_samples_leaf=5,
                max_features="sqrt", random_state=42, n_jobs=-1,
            ),
        )
        p_extra = another_classifier(
            "extratreesclassifier",
            ExtraTreesClassifier(
                n_estimators=80, min_samples_leaf=4,
                max_features="sqrt", random_state=42, n_jobs=-1,
            ),
        )
        parts = {
            "baseline": p_base,
            "specialists": p_special,
            "l2": p_l2,
            "forest": p_forest,
            "extra": p_extra,
        }
        ensemble = sum(WEIGHTS[name] * parts[name] for name in WEIGHTS)
        return {
            **parts,
            "blend25": 0.75 * p_base + 0.25 * p_special,
            "ensemble5": ensemble,
        }

    def one_fold(self, train, test, *, seed=42, cutoff=None):
        # Внутренние 3 фолда: выбор порога только из обучающей части.
        inner = {name: np.empty(len(self.gold), dtype=float) for name in NAMES}
        for fit, held in phone.grouped(train, self.truth, self.sellers, 3, seed):
            probs = self.predict(
                fit, held,
                additionally_excluded_sellers=self.sellers[test],
                cutoff=cutoff,
            )
            for name in NAMES:
                inner[name][held] = probs[name]
        outer = self.predict(train, test, cutoff=cutoff)
        result = {}
        for name in NAMES:
            trials = inner[name][train][None, :] >= self.threshold_grid[:, None]
            scores = self.team.metrics(
                self.truth[train], trials, self.masks[:, train]
            )[:, 2]
            threshold = float(self.threshold_grid[int(np.argmax(scores))])
            p = outer[name]
            result[name] = (p, p >= threshold, threshold)
        return result

    @staticmethod
    def empty_storage(count):
        return {
            name: (
                np.empty(count, dtype=float),
                np.empty(count, dtype=bool),
                np.empty(count, dtype=float),
            ) for name in NAMES
        }

    def summary(self, ids, storage):
        result = []
        for name in NAMES:
            _, pred, _ = storage[name]
            f1, mae, score = self.team.metrics(
                self.truth[ids], pred, self.masks[:, ids]
            )[0]
            no = self.no_survey[ids]
            yt, yp = self.truth[ids][no], pred[no]
            tp = np.count_nonzero((yt == 1) & yp)
            fp = np.count_nonzero((yt == 0) & yp)
            fn = np.count_nonzero((yt == 1) & ~yp)
            result.append({
                "model": name,
                "score": float(score),
                "f1": float(f1),
                "cat_share_mae": float(mae),
                "errors": int(np.count_nonzero(self.truth[ids] != pred)),
                "without_survey_f1": float(2 * tp / (2 * tp + fp + fn))
                if 2 * tp + fp + fn else 0.0,
            })
        return result

    def store(self, ids, storage, output):
        data = {
            "listing_id": self.gold["listing_id"].iloc[ids].to_numpy(),
            "true_label": self.truth[ids],
            "has_survey": (~self.no_survey[ids]).astype(int),
        }
        for name, (prob, pred, threshold) in storage.items():
            data[name + "_probability"] = prob
            data[name + "_threshold"] = threshold
            data[name + "_prediction"] = pred.astype(int)
        pd.DataFrame(data).to_csv(ROOT / output, index=False)
        print("Прогнозы:", output, flush=True)


def verify_baseline(exp, preds, score):
    if not np.isclose(score, EXPECTED_RANDOM, atol=1e-4):
        raise RuntimeError(
            f"Не совпал контрольный score seed42: {score:.6f}, "
            f"ожидалось {EXPECTED_RANDOM:.6f}"
        )
    original = pd.read_csv(phone.PACKAGE / "oof_seed42.csv").set_index("listing_id")
    reference = original.loc[exp.gold["listing_id"]]
    actual_probability, actual_prediction, _ = preds["baseline"]
    if not np.allclose(reference["deal_probability"].to_numpy(),
                       actual_probability, atol=1e-6):
        raise RuntimeError("Исходные вероятности не совпали с oof_seed42.csv")
    if not np.array_equal(reference["is_deal"].to_numpy(),
                          actual_prediction.astype(int)):
        raise RuntimeError("Исходные бинарные ответы не совпали с oof_seed42.csv")
    print("КОНТРОЛЬ seed42 ПРОЙДЕН: score и все 300 прогнозов совпали!", flush=True)


def run_random(exp, repeats):
    records = []
    ids = np.arange(len(exp.gold))
    for seed in range(42, 42 + repeats):
        storage = exp.empty_storage(len(ids))
        for fold, (train, test) in enumerate(
            phone.grouped(ids, exp.truth, exp.sellers, 5, seed), 1
        ):
            outcome = exp.one_fold(train, test, seed=seed)
            for name, (prob, pred, threshold) in outcome.items():
                storage[name][0][test] = prob
                storage[name][1][test] = pred
                storage[name][2][test] = threshold
            print(f"seed {seed}: фолд {fold}/5 готов", flush=True)
        summaries = exp.summary(ids, storage)
        baseline = next(row for row in summaries if row["model"] == "baseline")
        if seed == 42:
            verify_baseline(exp, storage, baseline["score"])
            exp.store(ids, storage, "ksucq_multi_ensemble_seed42.csv")
        for row in summaries:
            records.append({"seed": seed, **row})
        print(f"seed {seed}: " + ", ".join(
            f"{row['model']}={row['score']:.4f}" for row in summaries
        ), flush=True)

    data = pd.DataFrame(records)
    data.to_csv(ROOT / "ksucq_multi_ensemble_by_seed.csv", index=False)
    means = data.groupby("model")[
        ["score", "f1", "cat_share_mae", "without_survey_f1"]
    ].mean()
    means["cat_share_mae"] *= 100
    print("\nСРЕДНИЕ НА", repeats, "РАЗБИЕНИЯХ (MAE в процентных пунктах)")
    print(means.reindex(NAMES).round(4).to_string())
    print("Результаты: ksucq_multi_ensemble_by_seed.csv", flush=True)


def run_temporal(exp):
    exp.set_dates()
    late_ids, blocks = forward.chronological_windows(
        exp.gold_dates, exp.sellers
    )
    storage = exp.empty_storage(len(late_ids))
    for i, (train, test, slots) in enumerate(blocks, 1):
        cutoff = exp.gold_dates[test].min()
        outcome = exp.one_fold(train, test, seed=42, cutoff=cutoff)
        for name, (prob, pred, threshold) in outcome.items():
            storage[name][0][slots] = prob
            storage[name][1][slots] = pred
            storage[name][2][slots] = threshold
        print(f"Временное окно {i}/{len(blocks)}: "
              f"train={len(train)}, test={len(test)}", flush=True)

    result = pd.DataFrame(exp.summary(late_ids, storage))
    control = float(result.loc[result.model.eq("baseline"), "score"].iloc[0])
    if not np.isclose(control, EXPECTED_FORWARD, atol=1e-4):
        raise RuntimeError(
            f"Не совпал контроль временной проверки: {control:.6f}, "
            f"ожидалось {EXPECTED_FORWARD:.6f}"
        )
    print("КОНТРОЛЬ временной проверки ПРОЙДЕН", flush=True)
    exp.store(late_ids, storage, "ksucq_multi_ensemble_forward_3x50.csv")
    result.to_csv(ROOT / "ksucq_multi_ensemble_forward_summary.csv", index=False)
    result["cat_share_mae"] *= 100
    print("\nВРЕМЕННАЯ ПРОВЕРКА (MAE в процентных пунктах)")
    print(result.round(4).to_string(index=False), flush=True)
    print("ВНИМАНИЕ: поздние 150 объявлений использовались в прежних "
          "экспериментах. Это диагностический набор, не независимый тест.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats от 1 до 20")
    for path in (
        phone.PACKAGE / "metrics.json",
        phone.PACKAGE / "features.parquet",
        phone.PACKAGE / "oof_seed42.csv",
        phone.LISTINGS,
        phone.BUNDLE / "run_model.py",
    ):
        if not path.is_file():
            parser.error(f"Не найден файл: {path}")

    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    fields = config["base_features"]
    gold, weak = phone.get_data(fields)
    exp = MultiModelExperiment(team, gold, weak, fields)
    print(f"Данные: {len(gold)} подтверждённых, {len(weak)} слабых меток")
    print("Проверяем: baseline, specialists, blend25, L2, forest, extra, ensemble5")
    print("Веса ensemble5:", WEIGHTS)
    run_random(exp, args.repeats)
    if args.temporal:
        run_temporal(exp)
    print("\nЭто ЛОКАЛЬНЫЕ оценки. Командная модель и Git не менялись.")


if __name__ == "__main__":
    main()
