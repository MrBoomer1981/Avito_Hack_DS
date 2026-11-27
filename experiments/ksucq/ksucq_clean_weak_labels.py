"""Авито: проверка удаления неоднозначных слабых меток «Другая причина».

Сравниваем ТОЛЬКО два варианта одного и того же учителя/студента:
  baseline  — 5827 слабых меток, как в модели команды;
  no_other  — исключаем метки с ответом «Другая причина».

Запуск из корня Avito_Hack_DS:
    python3 ksucq_clean_weak_labels.py --repeats 10 --temporal

Нужны прежние скрипты ksucq_phone_experiment.py и ksucq_phone_forward.py.
Файлы внутри ML/ и исходные данные не изменяются.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ksucq_phone_experiment as phone
import ksucq_phone_forward as forward

NAMES = ("baseline", "no_other")
EXPECTED_SEED42 = 27.940397084123454
EXPECTED_FORWARD = 18.095366792441958
OUT = Path(__file__).resolve().parent


class Experiment:
    def __init__(self, team, gold, weak, fields):
        self.team = team
        self.gold, self.weak = gold, weak
        self.fields = list(fields)
        self.teacher_fields = [x for x in fields if x != "answer"]
        self.x = gold[self.fields]
        self.weak_x = weak[self.teacher_fields]
        self.y = gold["is_deal"].to_numpy(dtype=int)
        self.sellers = gold["seller_id"].to_numpy()
        self.weak_sellers = weak["seller_id"].to_numpy()
        self.weak_y = weak["weak_label"].to_numpy(dtype=int)
        self.keep_weak = weak["survey_answer_raw"].ne("Другая причина").to_numpy()
        self.no_survey = gold["answer"].eq("Нет данных").to_numpy()
        categories = sorted(gold["category"].dropna().unique())
        self.masks = np.vstack([gold["category"].eq(c).to_numpy(dtype=int) for c in categories])
        self.thresholds = np.asarray(team.THRESHOLDS)
        self.gold_dates = None
        self.weak_dates = None

    def set_dates(self):
        forward.add_dates(self.gold, self.weak)
        self.gold_dates = self.gold["closed_at"].to_numpy()
        self.weak_dates = self.weak["closed_at"].to_numpy()

    def predict(self, train, test, additionally_excluded_sellers=(), cutoff=None):
        excluded_sellers = np.concatenate([
            np.asarray(additionally_excluded_sellers, dtype=self.sellers.dtype),
            self.sellers[test],
        ])
        allowed = ~np.isin(self.weak_sellers, excluded_sellers)
        if cutoff is not None:
            if self.weak_dates is None:
                raise RuntimeError("Перед временной проверкой нужно загрузить даты")
            allowed &= self.weak_dates < cutoff

        both = np.concatenate([train, test])
        frame = self.x.iloc[both].copy()
        no_survey = frame["answer"].eq("Нет данных").to_numpy()
        results = {}
        for name, mask in (
            ("baseline", allowed),
            ("no_other", allowed & self.keep_weak),
        ):
            if np.unique(self.weak_y[mask]).size < 2:
                raise RuntimeError(f"Учителю {name} не хватает меток обоих классов")
            teacher = self.team.build_model(self.teacher_fields)
            teacher.fit(self.weak_x.iloc[mask], self.weak_y[mask])
            teacher_score = teacher.decision_function(frame[self.teacher_fields])
            data = frame.assign(
                weak_without=teacher_score * no_survey,
                weak_with=teacher_score * ~no_survey,
            )
            student = self.team.build_model(data.columns)
            student.fit(data.iloc[:len(train)], self.y[train])
            results[name] = student.predict_proba(data.iloc[len(train):])[:, 1]
        return results

    def fold(self, train, test, *, seed=42, cutoff=None):
        inner = {name: np.empty(len(self.gold)) for name in NAMES}
        for fit, held in phone.grouped(train, self.y, self.sellers, 3, seed):
            probs = self.predict(
                fit, held, additionally_excluded_sellers=self.sellers[test], cutoff=cutoff
            )
            for name in NAMES:
                inner[name][held] = probs[name]
        outer = self.predict(train, test, cutoff=cutoff)
        answers = {}
        for name in NAMES:
            trial = inner[name][train][None, :] >= self.thresholds[:, None]
            scores = self.team.metrics(self.y[train], trial, self.masks[:, train])[:, 2]
            threshold = float(self.thresholds[int(np.argmax(scores))])
            p = outer[name]
            answers[name] = (p, p >= threshold, threshold)
        return answers

    def summary(self, ids, results):
        outcome = {}
        for name in NAMES:
            prob, pred, _ = results[name]
            f1, mae, score = self.team.metrics(self.y[ids], pred, self.masks[:, ids])[0]
            no_survey = self.no_survey[ids]
            true_without = self.y[ids][no_survey]
            pred_without = pred[no_survey]
            tp = int(np.sum((true_without == 1) & pred_without))
            fp = int(np.sum((true_without == 0) & pred_without))
            fn = int(np.sum((true_without == 1) & ~pred_without))
            outcome[name] = {
                "score": float(score),
                "f1": float(f1),
                "cat_share_mae_pp": float(mae * 100),
                "errors": int(np.count_nonzero(pred != self.y[ids])),
                "f1_without_survey": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            }
        return outcome

    def random_cv(self, seed):
        ids = np.arange(len(self.gold))
        results = {
            name: (
                np.empty(len(ids)),
                np.empty(len(ids), dtype=bool),
                np.empty(len(ids)),
            ) for name in NAMES
        }
        for fold_index, (train, test) in enumerate(phone.grouped(ids, self.y, self.sellers, 5, seed), 1):
            pred = self.fold(train, test, seed=seed)
            for name in NAMES:
                p, ans, threshold = pred[name]
                results[name][0][test] = p
                results[name][1][test] = ans
                results[name][2][test] = threshold
            print(f"  seed {seed}: фолд {fold_index}/5", flush=True)
        return ids, results, self.summary(ids, results)

    def temporal_cv(self):
        if self.gold_dates is None:
            self.set_dates()
        late, windows = forward.chronological_windows(self.gold_dates, self.sellers)
        results = {
            name: (
                np.empty(len(late)),
                np.empty(len(late), dtype=bool),
                np.empty(len(late)),
            ) for name in NAMES
        }
        for block_index, (train, test, slots) in enumerate(windows, 1):
            pred = self.fold(train, test, seed=42, cutoff=self.gold_dates[test].min())
            for name in NAMES:
                p, ans, threshold = pred[name]
                results[name][0][slots] = p
                results[name][1][slots] = ans
                results[name][2][slots] = threshold
            print(f"  поздние объявления: окно {block_index}/{len(windows)}", flush=True)
        return late, results, self.summary(late, results)

    def save(self, path, ids, results):
        df = pd.DataFrame({
            "listing_id": self.gold["listing_id"].iloc[ids].to_numpy(),
            "true_label": self.y[ids],
            "has_survey": (~self.no_survey[ids]).astype(int),
        })
        for name in NAMES:
            p, pred, threshold = results[name]
            df[f"{name}_probability"] = p
            df[f"{name}_threshold"] = threshold
            df[f"{name}_prediction"] = pred.astype(int)
        df.to_csv(OUT / path, index=False)
        return df


def require_control(observed, expected, description):
    if abs(observed - expected) > 1e-4:
        raise RuntimeError(f"КОНТРОЛЬ НЕ ПРОЙДЕН ({description}): {observed:.6f} вместо {expected:.6f}")
    print(f"  Контроль {description} ПРОЙДЕН", flush=True)


def show(heading, summary):
    print(f"\n{heading}", flush=True)
    for name in NAMES:
        r = summary[name]
        print(f"  {name:8s} score={r['score']:.4f}/30 "
              f"F1={r['f1']:.4f} CatShareMAE={r['cat_share_mae_pp']:.2f} п.п. "
              f"ошибок={r['errors']} F1 без опроса={r['f1_without_survey']:.4f}", flush=True)
    print(f"  Изменение: {summary['no_other']['score']-summary['baseline']['score']:+.4f} балла", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats: от 1 до 20")

    team = phone.load_module(phone.BUNDLE / "run_model.py")
    if "chat_depth_state" not in team.CATEGORIES:
        team.CATEGORIES += ("chat_depth_state",)
    config = json.loads((phone.PACKAGE / "metrics.json").read_text(encoding="utf-8"))
    gold, weak = phone.get_data(config["base_features"])
    exp = Experiment(team, gold, weak, config["base_features"])
    print(f"Подтверждённых меток: {len(gold)}; слабых: {len(weak)}; "
          f"без «Другой причины»: {exp.keep_weak.sum()}", flush=True)

    rows = []
    for seed in range(42, 42 + args.repeats):
        ids, probs, score = exp.random_cv(seed)
        if seed == 42:
            require_control(score["baseline"]["score"], EXPECTED_SEED42, "seed42")
            old = pd.read_csv(phone.PACKAGE / "oof_seed42.csv").set_index("listing_id")
            old = old.loc[gold["listing_id"]]
            if not np.allclose(old["deal_probability"].to_numpy(), probs["baseline"][0], atol=1e-6) \
                    or not np.array_equal(old["is_deal"].to_numpy(), probs["baseline"][1].astype(int)):
                raise RuntimeError("Контрольные 300 прогнозов не совпали с моделью команды")
            print("  Все 300 исходных прогнозов совпали!", flush=True)
            exp.save("ksucq_clean_weak_seed42.csv", ids, probs)
        print(f"seed {seed}: baseline={score['baseline']['score']:.4f}, "
              f"no_other={score['no_other']['score']:.4f}", flush=True)
        for name in NAMES:
            rows.append({"seed": seed, "model": name, **score[name]})

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ksucq_clean_weak_by_seed.csv", index=False)
    means = table.groupby("model")[
        ["score", "f1", "cat_share_mae_pp", "errors", "f1_without_survey"]
    ].mean()
    show("========== СРЕДНИЕ ПО РАЗБИЕНИЯМ ==========", means.to_dict("index"))
    print("Сохранено: ksucq_clean_weak_by_seed.csv", flush=True)

    if args.temporal:
        late, probs, score = exp.temporal_cv()
        require_control(score["baseline"]["score"], EXPECTED_FORWARD, "временная 3×50")
        show("========== ПОЗДНИЕ ОБЪЯВЛЕНИЯ ==========", score)
        exp.save("ksucq_clean_weak_forward.csv", late, probs)
        print("Сохранено: ksucq_clean_weak_forward.csv", flush=True)

    print("Готово. Это локальные проверки; исходные данные и код команды не менялись.")


if __name__ == "__main__":
    main()
