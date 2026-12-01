"""Refine the weak-label teacher signal on the Avito deal classifier."""

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from compare_forward import windows
from try_weak_labels import SURVEY, grouped, metrics, read_training


BASE = "gold_14_plus_2"
EXISTING = "existing_teacher"
VARIANTS = (
    BASE, EXISTING, "teacher_only_without_survey", "separate_by_survey", "clip_teacher_log_odds",
    "teacher_without_other", "teacher_without_other_only_without_survey", "weighted_teacher",
    "two_teachers", "soft_teacher_crossfit", "soft_teacher_only_without_survey",
    "separate_without_other", "separate_weighted", "separate_soft", "shared_with_missing_adjustment",
)
WEIGHTS = {"Продал на Авито": 1.0, "Передумал продавать": 1.0,
           "Продал в другом месте": .75, "Другая причина": .25}


class Teachers:
    def __init__(self, model, gold, weak, features, variants):
        self.model = model
        self.variants = variants
        self.gold = gold[features]
        self.gold_inputs_for_teacher = self.gold.drop(columns="answer")
        self.weak = weak[self.gold_inputs_for_teacher.columns]
        self.gold_answer = gold.answer.to_numpy()
        self.weak_answer = weak.answer.to_numpy()
        self.gold_y = gold.is_deal.to_numpy(dtype=int)
        self.weak_y = weak.weak_label.to_numpy(dtype=int)
        self.gold_seller = gold.seller_id.to_numpy()
        self.weak_seller = weak.seller_id.to_numpy()
        self.weak_dates = weak.closed_at.to_numpy()
        self.has_survey = self.gold_answer != "Нет данных"
        self.weights = weak.answer.map(WEIGHTS).to_numpy(dtype=float)

    def hard_teacher(self, weak_idx, predict, weight=None):
        estimator = self.model.build_model(self.weak.columns)
        kwargs = {} if weight is None else {"logisticregression__sample_weight": weight}
        estimator.fit(self.weak.iloc[weak_idx], self.weak_y[weak_idx], **kwargs)
        return estimator.decision_function(self.gold_inputs_for_teacher.iloc[predict])

    def calibrated_answer_probability(self, calibration):
        probabilities = {}
        for answer, rule in SURVEY.items():
            observed = self.gold_y[calibration][self.gold_answer[calibration] == answer]
            probabilities[answer] = (observed.sum() + 4 * rule) / (len(observed) + 4)
        return probabilities

    def soft_teacher(self, weak_idx, calibration, predict):
        assert not np.intersect1d(self.gold_seller[calibration], self.gold_seller[predict]).size
        prior = self.calibrated_answer_probability(calibration)
        q = np.array([prior[a] for a in self.weak_answer[weak_idx]])
        pipeline = self.model.build_model(self.weak.columns)
        transform, classifier = pipeline[:-1], pipeline.steps[-1][1]
        encoded = transform.fit_transform(self.weak.iloc[weak_idx])
        doubled = sparse.vstack([encoded, encoded], format="csr") if sparse.issparse(encoded) else np.vstack([encoded, encoded])
        soft_y = np.repeat([0, 1], len(q))
        classifier.fit(doubled, soft_y, sample_weight=np.concatenate([1 - q, q]))
        return classifier.decision_function(transform.transform(self.gold_inputs_for_teacher.iloc[predict]))

    def crossfit_soft_score(self, train, test, allowed):
        score = np.empty(len(self.gold))
        for calibration, held in grouped(train, self.gold_y, self.gold_seller, 3, 73):
            weak_idx = np.flatnonzero(allowed & ~np.isin(self.weak_seller, self.gold_seller[held]))
            score[held] = self.soft_teacher(weak_idx, calibration, held)
        score[test] = self.soft_teacher(np.flatnonzero(allowed), train, test)
        return score

    def predict(self, train, test, outer_sellers=(), cutoff=None):
        held_sellers = np.concatenate([np.asarray(outer_sellers, dtype=np.int64), self.gold_seller[test]])
        assert not np.intersect1d(self.gold_seller[train], held_sellers).size
        allowed = ~np.isin(self.weak_seller, held_sellers)
        if cutoff is not None:
            allowed &= self.weak_dates < cutoff
        weak = np.flatnonzero(allowed)
        strict = np.flatnonzero(allowed & (self.weak_answer != "Другая причина"))
        predict = np.concatenate([train, test])
        n_train = len(train)
        missing = ~self.has_survey[predict]

        hard = self.hard_teacher(weak, predict)
        no_other = self.hard_teacher(strict, predict)
        weighted = self.hard_teacher(weak, predict, self.weights[weak])
        needs_soft = any("soft" in name for name in self.variants)
        soft = self.crossfit_soft_score(train, test, allowed)[predict] if needs_soft else np.zeros(len(predict))
        frame = self.gold.iloc[predict]

        def score_student(**extra):
            data = frame.assign(**extra)
            classifier = self.model.build_model(data.columns).fit(data.iloc[:n_train], self.gold_y[train])
            return classifier.predict_proba(data.iloc[n_train:])[:, 1]

        inputs = {
            BASE: {},
            EXISTING: {"weak_model_log_odds": hard},
            "teacher_only_without_survey": {"weak_model_log_odds": hard * missing},
            "separate_by_survey": {"weak_without": hard * missing, "weak_with": hard * ~missing},
            "clip_teacher_log_odds": {"weak_model_log_odds": np.clip(hard, -2, 2)},
            "teacher_without_other": {"weak_model_log_odds": no_other},
            "teacher_without_other_only_without_survey": {"weak_model_log_odds": no_other * missing},
            "weighted_teacher": {"weak_model_log_odds": weighted},
            "two_teachers": {"weak_model_log_odds": hard, "weak_without_other": no_other},
            "soft_teacher_crossfit": {"weak_model_log_odds": soft},
            "soft_teacher_only_without_survey": {"weak_model_log_odds": soft * missing},
            "separate_without_other": {"weak_without": no_other * missing, "weak_with": no_other * ~missing},
            "separate_weighted": {"weak_without": weighted * missing, "weak_with": weighted * ~missing},
            "separate_soft": {"weak_without": soft * missing, "weak_with": soft * ~missing},
            "shared_with_missing_adjustment": {"weak_model_log_odds": hard, "weak_missing_adjustment": hard * missing},
        }
        return {name: score_student(**inputs[name]) for name in self.variants}


def evaluate_fold(model, teachers, truth, groups, masks, train, test, seed, cutoff=None):
    inner = {name: np.empty(len(truth)) for name in teachers.variants}
    for fit, val in grouped(train, truth, groups, 3, seed):
        for name, p in teachers.predict(fit, val, groups[test], cutoff).items():
            inner[name][val] = p
    later = teachers.predict(train, test, cutoff=cutoff)
    thresholds = np.asarray(model.THRESHOLDS)
    outcome = {}
    for name, p in later.items():
        trials = inner[name][train] >= thresholds[:, None]
        best = model.metrics(truth[train], trials, masks[:, train])[:, 2].argmax()
        outcome[name] = p, p >= thresholds[best]
    return outcome


def run(root, model, bundle, only):
    gold, weak, features, _ = read_training(root, bundle, model)
    model.CATEGORIES += ("chat_depth_state",)
    if only and (unknown := set(only) - set(VARIANTS)):
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    variants = [name for name in VARIANTS if not only or name in (BASE, EXISTING) or name in only]
    teachers = Teachers(model, gold, weak, features, variants)
    truth, groups, dates = teachers.gold_y, teachers.gold_seller, gold.closed_at.to_numpy()
    masks = np.vstack([gold.category.eq(c) for c in sorted(gold.category.dropna().unique())]).astype(int)
    results = {name: {"by_seed": [], "temporal": {}} for name in variants}

    def empty(n):
        return {name: (np.empty(n), np.empty(n, dtype=bool)) for name in variants}

    def summarize(rows, p, pred):
        record = metrics(model, truth[rows], masks[:, rows], p, pred)
        for name, s in (("without_survey", ~teachers.has_survey[rows]), ("with_survey", teachers.has_survey[rows])):
            record[name] = {"n": int(s.sum()), **metrics(model, truth[rows[s]], masks[:, rows[s]], p[s], pred[s])}
        return record

    all_ids = np.arange(len(gold))
    for seed in range(42, 62):
        accum = empty(len(gold))
        for train, test in grouped(all_ids, truth, groups, 5, seed):
            result = evaluate_fold(model, teachers, truth, groups, masks, train, test, seed)
            for name, (p, pred) in result.items():
                accum[name][0][test], accum[name][1][test] = p, pred
        for name, (p, pred) in accum.items():
            results[name]["by_seed"].append({"seed": seed, **summarize(all_ids, p, pred)})
        print("seed", seed, "done", flush=True)
    for name, expected in ((BASE, 25.58503), (EXISTING, 25.663346)):
        assert abs(np.mean([r["score"] for r in results[name]["by_seed"]]) - expected) < 1e-5

    late = np.flatnonzero(dates >= np.sort(dates)[150])
    for size in (25, 30, 50, 75, 150):
        blocks = list(windows(dates, groups, size, late))
        np.testing.assert_array_equal(np.sort(np.concatenate([slots for _, _, slots in blocks])),
                                      np.arange(len(late)))
        accum = empty(len(late))
        for train, test, slots in blocks:
            result = evaluate_fold(model, teachers, truth, groups, masks, train, test, 42, dates[test].min())
            for name, (p, pred) in result.items():
                accum[name][0][slots], accum[name][1][slots] = p, pred
        for name, (p, pred) in accum.items():
            value = summarize(late, p, pred)
            if size == 50:
                last = blocks[-1][2]
                value["last_50"] = summarize(late[last], p[last], pred[last])
            results[name]["temporal"][f"{len(blocks)}x{size}"] = value
        print("temporal", size, "done", flush=True)
    assert abs(results[EXISTING]["temporal"]["3x50"]["score"] - 20.7691) < 1e-4
    return {"verified": len(gold), "weak": len(weak), "teacher_fields": teachers.weak.columns.tolist(),
            "variants": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary, threadpool_limits(limits=1):
        with zipfile.ZipFile(args.root / "19.44_лучшее_решение/avito_team_bundle.zip") as archive:
            for name in ("run_model.py", "deals/validation.parquet", "deals/features.parquet"):
                archive.extract(f"avito_team_bundle/{name}", temporary)
        bundle = Path(temporary) / "avito_team_bundle"
        sys.path.insert(0, str(bundle))
        import run_model as model

        data = run(args.root, model, bundle, args.only)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
