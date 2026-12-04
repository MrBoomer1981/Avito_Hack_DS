"""Эксперимент для Авито: общая модель против моделей с/без опроса.

Запуск из корня Avito_Hack_DS (рядом должны лежать ранее проверенные
ksucq_phone_experiment.py и ksucq_phone_forward.py):

    python3 ksucq_survey_specialists.py --repeats 1 --temporal
    python3 ksucq_survey_specialists.py --repeats 10 --temporal

Сравниваем:
    baseline     -- исходная общая модель команды;
    specialists  -- два независимых классификатора (опрос есть/нет);
    blend25      -- 75% общей вероятности и 25% специалиста.

Во всех случаях один и тот же учитель, одинаковые исходные признаки,
внутренние и внешние групповые разбиения. Пороги подбираются только
на обучающих фолдах. Для времени слабые метки ограничиваются датой.
Не изменяет готовые модели, данные или файлы в ML/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ksucq_phone_experiment as phone
import ksucq_phone_forward as forward

ROOT = Path(__file__).resolve().parent
NAMES = ("baseline", "specialists", "blend25")
EXPECTED_RANDOM = 27.940397084123454
EXPECTED_FORWARD = 18.095366792441958
MISSING = "Нет данных"


class Experiment:
    def __init__(self, team, gold, weak, fields):
        self.team = team
        self.gold, self.weak = gold, weak
        self.fields = list(fields)
        self.teacher_fields = [c for c in fields if c != "answer"]
        self.truth = gold["is_deal"].to_numpy(dtype=int)
        self.sellers = gold["seller_id"].to_numpy()
        self.weak_sellers = weak["seller_id"].to_numpy()
        self.weak_labels = weak["weak_label"].to_numpy(dtype=int)
        self.x = gold[self.fields]
        self.weak_x = weak[self.teacher_fields]
        self.no_survey = gold["answer"].eq(MISSING).to_numpy()
        categories = sorted(gold["category"].dropna().unique())
        self.masks = np.vstack([
            gold["category"].eq(cat).to_numpy(dtype=int) for cat in categories
        ])
        self.threshold_grid = np.asarray(team.THRESHOLDS)
        self.gold_dates = None
        self.weak_dates = None

    def set_dates(self):
        forward.add_dates(self.gold, self.weak)
        self.gold_dates = self.gold["closed_at"].to_numpy()
        self.weak_dates = self.weak["closed_at"].to_numpy()

    def predict(self, train, test, additionally_excluded_sellers=(), cutoff=None):
        """Обучить учителя и три варианта без доступа к меткам test."""
        excluded = np.concatenate([
            np.asarray(additionally_excluded_sellers, dtype=self.sellers.dtype),
            self.sellers[test],
        ])
        allowed = ~np.isin(self.weak_sellers, excluded)
        if cutoff is not None:
            if self.weak_dates is None:
                raise RuntimeError("Перед временной проверкой нужно загрузить даты")
            allowed &= self.weak_dates < cutoff
        if not np.any(allowed):
            raise RuntimeError("Для учителя не осталось слабых меток")

        teacher = self.team.build_model(self.teacher_fields)
        teacher.fit(self.weak_x.iloc[allowed], self.weak_labels[allowed])

        indices = np.concatenate([train, test])
        n_train = len(train)
        x = self.x.iloc[indices].copy()
        teacher_score = teacher.decision_function(x[self.teacher_fields])
        missing = x["answer"].eq(MISSING).to_numpy()
        x["weak_without"] = teacher_score * missing
        x["weak_with"] = teacher_score * ~missing

        # Общая модель: полностью такой же алгоритм, как в проверенном коде.
        common = self.team.build_model(x.columns)
        common.fit(x.iloc[:n_train], self.truth[train])
        p_common = common.predict_proba(x.iloc[n_train:])[:, 1]
        p_special = p_common.copy()

        # Два независимых классификатора, но признаки и учитель те же.
        train_no_survey = self.no_survey[train]
        test_no_survey = self.no_survey[test]
        for branch in (False, True):
            training_rows = np.flatnonzero(train_no_survey == branch)
            testing_rows = np.flatnonzero(test_no_survey == branch)
            if not len(testing_rows):
                continue
            branch_labels = self.truth[train][training_rows]
            # Если примеров недостаточно или только один класс, используем общую модель.
            if len(training_rows) < 12 or np.unique(branch_labels).size < 2:
                continue
            specialist = self.team.build_model(x.columns)
            specialist.fit(x.iloc[training_rows], branch_labels)
            p_special[testing_rows] = specialist.predict_proba(
                x.iloc[n_train + testing_rows]
            )[:, 1]

        return {
            "baseline": p_common,
            "specialists": p_special,
            "blend25": 0.75 * p_common + 0.25 * p_special,
        }

    def outer_fold(self, train, test, *, seed=42, cutoff=None):
        inner = {name: np.empty(len(self.gold), dtype=float) for name in NAMES}
        for fit, held in phone.grouped(train, self.truth, self.sellers, 3, seed):
            probabilities = self.predict(
                fit, held,
                additionally_excluded_sellers=self.sellers[test],
                cutoff=cutoff,
            )
            for name in NAMES:
                inner[name][held] = probabilities[name]
        outer = self.predict(train, test, cutoff=cutoff)
        result = {}
        for name in NAMES:
            candidates = inner[name][train][None, :] >= self.threshold_grid[:, None]
            scores = self.team.metrics(self.truth[train], candidates, self.masks[:, train])[:, 2]
            threshold = float(self.threshold_grid[int(np.argmax(scores))])
            probability = outer[name]
            result[name] = (probability, probability >= threshold, threshold)
        return result

    def assess(self, ids, predictions):
        output = {}
        for name in NAMES:
            p, pred, thresholds = predictions[name]
            f1, mae, score = self.team.metrics(
                self.truth[ids], pred, self.masks[:, ids]
            )[0]
            result = {
                "score": float(score),
                "f1": float(f1),
                "cat_share_mae": float(mae),
                "errors": int(np.count_nonzero(pred != self.truth[ids])),
            }
            for label, branch in (("without_survey", True), ("with_survey", False)):
                mask = self.no_survey[ids] == branch
                yy, pp = self.truth[ids][mask], pred[mask]
                tp = int(np.sum((yy == 1) & (pp == 1)))
                false_pos = int(np.sum((yy == 0) & (pp == 1)))
                false_neg = int(np.sum((yy == 1) & (pp == 0)))
                denom = 2 * tp + false_pos + false_neg
                result[label] = {
                    "n": int(mask.sum()),
                    "errors": int(np.count_nonzero(yy != pp)),
                    "f1": float(2 * tp / denom) if denom else 0.0,
                }
            output[name] = result
        return output

    def random_cv(self, seed):
        all_ids = np.arange(len(self.gold))
        result = {
            name: (
                np.empty(len(self.gold), dtype=float),
                np.empty(len(self.gold), dtype=bool),
                np.empty(len(self.gold), dtype=float),
            ) for name in NAMES
        }
        for fold, (train, test) in enumerate(
            phone.grouped(all_ids, self.truth, self.sellers, 5, seed), 1
        ):
            outcome = self.outer_fold(train, test, seed=seed)
            for name in NAMES:
                p, pred, threshold = outcome[name]
                result[name][0][test] = p
                result[name][1][test] = pred
                result[name][2][test] = threshold
            print(f"  seed={seed}, фолд {fold}/5 готов", flush=True)
        return result, self.assess(all_ids, result)

    def temporal_cv(self):
        if self.gold_dates is None:
            self.set_dates()
        late_ids, windows = forward.chronological_windows(
            self.gold_dates, self.sellers
        )
        result = {
            name: (
                np.empty(len(late_ids), dtype=float),
                np.empty(len(late_ids), dtype=bool),
                np.empty(len(late_ids), dtype=float),
            ) for name in NAMES
        }
        for block, (train, test, slots) in enumerate(windows, 1):
            cutoff = self.gold_dates[test].min()
            outcome = self.outer_fold(train, test, seed=42, cutoff=cutoff)
            for name in NAMES:
                p, pred, threshold = outcome[name]
                result[name][0][slots] = p
                result[name][1][slots] = pred
                result[name][2][slots] = threshold
            print(f"  временное окно {block}/{len(windows)}: "
                  f"train={len(train)}, test={len(test)}", flush=True)
        return late_ids, result, self.assess(late_ids, result)

    def save_predictions(self, filename, ids, result):
        data = {
            "listing_id": self.gold["listing_id"].iloc[ids].to_numpy(),
            "true_label": self.truth[ids],
            "has_survey": (~self.no_survey[ids]).astype(int),
        }
        for name in NAMES:
            p, pred, threshold = result[name]
            data[f"{name}_probability"] = p
            data[f"{name}_threshold"] = threshold
            data[f"{name}_prediction"] = pred.astype(int)
        output = ROOT / filename
        pd.DataFrame(data).to_csv(output, index=False)
        print(f"  Сохранено: {output.name}", flush=True)


def display(heading, summary):
    print(f"\n{heading}")
    for name in NAMES:
        row = summary[name]
        print(f"  {name:12s} score={row['score']:.4f}/30 "
              f"F1={row['f1']:.4f} CatShareMAE={100 * row['cat_share_mae']:.2f} п.п. "
              f"ошибок={row['errors']} "
              f"F1 без опроса={row['without_survey']['f1']:.4f}", flush=True)


def check_baseline(actual, expected, label):
    if abs(actual - expected) > 0.0001:
        raise RuntimeError(
            f"КОНТРОЛЬ НЕ ПРОЙДЕН ({label}): "
            f"ожидалось {expected:.6f}, получилось {actual:.6f}. "
            "Не интерпретируйте эксперимент до выяснения причин."
        )
    print(f"  Контроль {label} совпал!", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1, help="Случайные разбиения: 1 или 10")
    parser.add_argument("--temporal", action="store_true", help="Дополнительно выполнить временную проверку 3×50")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats от 1 до 20")
    for path in (
        phone.PACKAGE / "metrics.json",
        phone.PACKAGE / "features.parquet",
        phone.LISTINGS,
        phone.BUNDLE / "run_model.py",
    ):
        if not path.exists():
            parser.error(f"Не найден необходимый файл: {path}")

    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    fields = config["base_features"]
    gold, weak = phone.get_data(fields)
    experiment = Experiment(team, gold, weak, fields)
    print(f"Данные: {len(gold)} подтверждённых, {len(weak)} слабых меток")
    print("Варианты: baseline; specialists; blend25")
    records = []
    for seed in range(42, 42 + args.repeats):
        preds, scores = experiment.random_cv(seed)
        if seed == 42:
            check_baseline(scores["baseline"]["score"], EXPECTED_RANDOM, "seed42")
            original = pd.read_csv(phone.PACKAGE / "oof_seed42.csv").set_index("listing_id")
            actual = original.loc[gold["listing_id"]]
            if not np.allclose(
                actual["deal_probability"].to_numpy(),
                preds["baseline"][0],
                atol=1e-6,
            ) or not np.array_equal(
                actual["is_deal"].to_numpy(), preds["baseline"][1].astype(int)
            ):
                raise RuntimeError("Контрольные прогнозы baseline не совпали с oof_seed42.csv")
            print("  Все 300 исходных прогнозов совпали!", flush=True)
            experiment.save_predictions("ksucq_specialists_seed42.csv", np.arange(len(gold)), preds)
        display(f"Результат seed={seed}", scores)
        for name in NAMES:
            records.append({"seed": seed, "model": name, **scores[name]})

    flat = pd.DataFrame([
        {
            "seed": r["seed"], "model": r["model"], "score": r["score"],
            "f1": r["f1"], "cat_share_mae": r["cat_share_mae"],
            "errors": r["errors"],
            "without_survey_f1": r["without_survey"]["f1"],
            "without_survey_errors": r["without_survey"]["errors"],
        }
        for r in records
    ])
    flat.to_csv(ROOT / "ksucq_specialists_by_seed.csv", index=False)
    print("\n========== СРЕДНИЕ ПО РАЗБИЕНИЯМ ==========", flush=True)
    means = flat.groupby("model")[
        ["score", "f1", "cat_share_mae", "without_survey_f1"]
    ].mean()
    for name in NAMES:
        row = means.loc[name]
        print(f"{name:12s} score={row.score:.4f} F1={row.f1:.4f} "
              f"MAE={row.cat_share_mae * 100:.2f} п.п. "
              f"F1 без опроса={row.without_survey_f1:.4f}", flush=True)
    print(f"Файл: ksucq_specialists_by_seed.csv", flush=True)

    if args.temporal:
        print("\n========== ВРЕМЕННАЯ ПРОВЕРКА 3×50 ==========", flush=True)
        late_ids, predictions, scores = experiment.temporal_cv()
        check_baseline(scores["baseline"]["score"], EXPECTED_FORWARD, "3×50")
        display("Результат поздних объявлений", scores)
        experiment.save_predictions("ksucq_specialists_forward_3x50.csv", late_ids, predictions)

    print("\nЭто локальные оценки. Изменения в модель команды НЕ внесены.", flush=True)


if __name__ == "__main__":
    main()
