"""Build the selected Avito classifier and its release data from the project source."""

import argparse
import json
import platform
import sys
import tempfile
import zipfile
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
import pandas as pd
import polars as pl
import scipy
import sklearn
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from threadpoolctl import threadpool_limits

from optimize_teacher import Teachers, evaluate_fold
from try_weak_labels import grouped, metrics, read_training

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from predict import student_features


MODE = "separate_by_survey"
VERSION = "avito_teacher_split_26_74"


def split_metadata(gold):
    y = gold.is_deal.to_numpy(dtype=int)
    sellers = gold.seller_id.to_numpy()
    categories = sorted(gold.category.dropna().unique())
    masks = np.vstack([gold.category.eq(c) for c in categories]).astype(int)
    return y, sellers, categories, masks


def final_threshold(team, teachers, truth, groups, masks):
    oof = np.empty(len(truth))
    for train, test in grouped(np.arange(len(truth)), truth, groups, 3, 42):
        oof[test] = teachers.predict(train, test)[MODE]
    grid = np.array(team.THRESHOLDS)
    scores = team.metrics(truth, oof >= grid[:, None], masks)[:, 2]
    selected = float(grid[scores.argmax()])
    return selected


def diagnostic_oof(team, gold, teachers, truth, groups, categories, masks, expected):
    p = np.empty(len(truth))
    pred = np.empty(len(truth), dtype=bool)
    fold_ids = np.empty(len(truth), dtype=int)
    for number, (train, test) in enumerate(grouped(np.arange(len(truth)), truth, groups, 5, 42), start=1):
        p[test], pred[test] = evaluate_fold(team, teachers, truth, groups, masks, train, test, 42)[MODE]
        fold_ids[test] = number
    measured = metrics(team, truth, masks, p, pred)
    assert all(abs(measured[k] - expected[k]) < 1e-12 for k in measured)
    measured["precision"] = float(precision_score(truth, pred))
    measured["recall"] = float(recall_score(truth, pred))
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    measured["confusion"] = {k: int(v) for k, v in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))}
    measured["categories"] = [
        {"category": c, "n": int(mask.sum()), "true_deal_share": float(truth[mask].mean()),
         "predicted_deal_share": float(pred[mask].mean())}
        for c, mask in zip(categories, masks.astype(bool))
    ]
    rows = pl.DataFrame({"listing_id": gold.listing_id.tolist(), "fold": fold_ids.tolist(),
                         "true_label": truth.tolist(), "is_deal": pred.astype(int).tolist(),
                         "deal_probability": p.tolist(), "model_version": [VERSION] * len(truth)})
    return rows, measured


def build(root, scripts, output):
    packaged_metrics = Path(__file__).resolve().parent.parent / "metrics.json"
    if packaged_metrics.is_file():
        chosen = json.loads(packaged_metrics.read_text(encoding="utf-8"))["variant"]
    else:
        reference = json.loads((scripts / "results_26_74.json").read_text(encoding="utf-8"))
        chosen = reference["variants"][MODE]
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        with zipfile.ZipFile(scripts / "avito_team_bundle.zip") as archive:
            for name in ("run_model.py", "deals/validation.parquet", "deals/features.parquet"):
                archive.extract(f"avito_team_bundle/{name}", tmp)
        team_dir = Path(tmp) / "avito_team_bundle"
        sys.path.insert(0, str(team_dir))
        import run_model as team

        gold, weak, base_fields, audit, catalog = read_training(root, team_dir, team, full_catalog=True)
        team.CATEGORIES += ("chat_depth_state",)
        truth, groups, categories, masks = split_metadata(gold)
        teachers = Teachers(team, gold, weak, base_fields, (MODE,))
        threshold = final_threshold(team, teachers, truth, groups, masks)
        oof, diagnostics = diagnostic_oof(
            team, gold, teachers, truth, groups, categories, masks, chosen["by_seed"][0],
        )

        teacher_fields = [c for c in base_fields if c != "answer"]
        teacher = team.build_model(teacher_fields).fit(weak[teacher_fields], weak.weak_label.astype(int))
        train = student_features(gold[base_fields], teacher, teacher_fields)
        student_fields = train.columns.tolist()
        student = team.build_model(student_fields).fit(train, truth)
        bundle = {"version": VERSION, "teacher": teacher, "student": student,
                  "threshold": threshold, "base_features": base_fields,
                  "teacher_features": teacher_fields, "student_features": student_fields}
        catalog_fields = ["listing_id", *base_fields]
        assert len(catalog) == 15274 and catalog.listing_id.is_unique

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output / "model.joblib", compress=3)
    pl.DataFrame(catalog[catalog_fields].to_dict(orient="list")).write_parquet(output / "features.parquet")
    oof.write_csv(output / "oof_seed42.csv")
    details = {
        "version": VERSION,
        "threshold": threshold,
        "teacher_training_rows": len(weak),
        "student_training_rows": len(gold),
        "catalog_rows": len(catalog),
        "base_features": base_fields,
        "teacher_features": teacher_fields,
        "student_features": student_fields,
        "survey_label_audit": audit,
        "mean_20": {
            k: mean(row[k] for row in chosen["by_seed"]) for k in ("score", "f1", "cat_share_mae", "roc_auc")
        },
        "diagnostics_seed_42": diagnostics,
        "variant": chosen,
        "runtime": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                    "polars": pl.__version__, "joblib": joblib.__version__},
    }
    (output / "metrics.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"threshold={threshold:.2f} catalog={len(catalog)} gold={len(gold)} weak={len(weak)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    build(args.root, args.root / "19.44_лучшее_решение", args.output)


if __name__ == "__main__":
    main()
