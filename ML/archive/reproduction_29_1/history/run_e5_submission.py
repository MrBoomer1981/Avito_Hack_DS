"""Paired validation and quota-preserving export for challenger and A2."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import logit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

ARCHIVED = "hybrid/feature_experiments/heterogeneous_results/"
ADVANCED = "hybrid/feature_experiments/advanced/"
RELEASE = "avito_team_model_26_74"
SOLUTIONS = "19.44_лучшее_решение"
VITRINA = Path("Avito_Hack_DS/DS/Shubin's_workspace/cleaned_data/parquet")
RECIPE = "REFERENCE_LR_TAB_LR_STUDENT"
A2 = "team_e5_plain_teacher"
ALPHAS = (.25, .50, .75, 1.)
MISSING = "Нет данных"


def parquet(path, columns=None, **kwargs):
    return pd.DataFrame(
        pl.read_parquet(path, columns=columns).to_dict(as_series=False)
    )


def notebook_source(root):
    notebook = json.loads((root / "Лучшие показатели/084F1.ipynb").read_text())
    env = {"np": np, "pd": pd}
    imports = ''.join(notebook["cells"][3]["source"]).split("PROJECT_DIR = ", 1)[0]
    exec(imports.replace("from pyarrow.parquet import read_schema\n", ""), env)
    for i, stop in ((5, "require_parquet_files(DATA_DIR)"), (6, "require_files(DATA_DIR,"), (8, None), (11, None)):
        code = ''.join(notebook["cells"][i]["source"])
        exec(code.split(stop, 1)[0] if stop else code, env)
    return env


def encode_local(windows, extra, model_path, workers):
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(workers)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.truncation_side = "right"
    model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True).to(device).eval()
    embeds = {}
    with torch.inference_mode():
        for group in (windows, extra):
            for start in range(0, len(group), 64):
                batch = group[start:start + 64]
                items = tokenizer(["query: " + row for row in batch], padding=True, truncation=True,
                                  max_length=256, return_tensors="pt").to(device)
                mask = items["attention_mask"].unsqueeze(-1)
                vectors = (model(**items).last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
                embeds.update(zip(batch, torch.nn.functional.normalize(vectors, dim=1).cpu().numpy(), strict=True))
                if start % 3200 == 0:
                    print(f"E5 · {len(embeds)}/{len(windows) + len(extra)}", flush=True)
    return embeds


def lexical_features(env, messages, ids):
    # A deterministic control with the notebook's exact event prototypes and sequence aggregation.
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(2, 5), n_features=2**18,
                                   alternate_sign=False, dtype=np.float32)
    events = env["EVENT_EXAMPLES"]
    scores = pd.DataFrame(0., index=messages.index, columns=list(events))
    for role, part in messages.groupby("author", sort=False):
        observed = vectorizer.transform(part.text)
        for event, by_role in events.items():
            examples = by_role.get(role)
            if examples:
                prototypes = vectorizer.transform([text for _, text in examples])
                scores.loc[part.index, event] = (observed @ prototypes.T).toarray().max(1)
    return env["aggregate_events"](scores, messages, ids).add_prefix("lexical_")


def reference_predictions(path, expected, protocol):
    frame = pd.read_csv(path)
    frame = frame.loc[frame.variant.eq(A2)].copy()
    if protocol == "grouped":
        required = ["seed", "fold", "listing_id"]
    else:
        required = ["listing_id"]
    if frame.duplicated(required).any() or len(frame) != expected:
        raise ValueError(f"Unexpected A2 key coverage in {path}.")
    if not frame.deal_probability.between(0., 1.).all():
        raise ValueError(f"Invalid A2 probabilities in {path}.")
    return frame.set_index(required, verify_integrity=True)


def quota_result(challenger, first, second, weight, category, ids):
    pred = challenger.copy()
    eligible = pd.notna(category)
    priority = second if weight == 1. else ((1 - weight) * logit(np.clip(first, 1e-7, 1 - 1e-7))
                                          + weight * logit(np.clip(second, 1e-7, 1 - 1e-7)))
    for key in np.unique(category[eligible]):
        rows = np.flatnonzero(category == key)
        quota = challenger[rows].sum()
        order = np.lexsort((ids[rows], -priority[rows]))
        pred[rows] = 0
        pred[rows[order[:quota]]] = 1
        assert pred[rows].sum() == quota
    assert np.array_equal(pred[~eligible], challenger[~eligible])
    return pred


def metrics(frame, label):
    actual = frame.is_deal.to_numpy()
    predicted = frame[label].to_numpy()
    s = frame.groupby("category")[["is_deal", label]].mean()
    mae = (s.is_deal - s[label]).abs().mean()
    f1 = f1_score(actual, predicted)
    score = 20 * np.clip((f1 - .60) / .25, 0, 1) + 10 * np.clip((.15 - mae) / .14, 0, 1)
    return {"rows": len(frame), "score": float(score), "f1": float(f1), "cat_share_mae": float(mae),
            "changed": int((predicted != frame.challenger).sum())}


def make_frame(target, challenger_probability, challenger, ranker):
    frame = target[["listing_id", "seller_id", "is_deal", "category_for_score"]].rename(
        columns={"category_for_score": "category"}).copy()
    frame["challenger_probability"] = challenger_probability
    frame["ranker_probability"] = ranker
    frame["challenger"] = challenger.astype(int)
    frame["ranker_threshold"] = (ranker >= .45).astype(int)
    for alpha in ALPHAS:
        frame[f"quota_mix_{alpha:g}"] = quota_result(challenger, challenger_probability, ranker, alpha,
                                                       frame.category.to_numpy(), frame.listing_id.to_numpy())
    return frame


def run(args, work):
    root = args.root.resolve()
    with ZipFile(root / "hybrid.zip") as z:
        for name in z.namelist():
            if name.count("/") == 1 and name.startswith("hybrid/") and name.endswith(".py"):
                z.extract(name, work)
        for file in ("features_advanced.parquet", "feature_metadata_advanced.json"):
            z.extract(ADVANCED + file, work)
        holdout = pd.read_csv(z.open(ARCHIVED + "latest_holdout_predictions.csv")).set_index("listing_id")
        original = pd.read_csv(z.open(ARCHIVED + "test_predictions.csv")).set_index("listing_id")
        original_report = json.loads(z.read(ARCHIVED + "heterogeneous_report.json"))
    with ZipFile(root / SOLUTIONS / f"{RELEASE}.zip") as z:
        z.extract(f"{RELEASE}/features.parquet", work)

    sys.path.insert(0, str(work / "hybrid"))
    # The archived challenger uses pandas' parquet API. Use the installed reader.
    pd.read_parquet = parquet
    import run_avito_heterogeneous_experiments as challenger
    catalog, gold, weak, test, _, _ = challenger.base.load_inputs(
        work / ADVANCED / "features_advanced.parquet", work / ADVANCED / "feature_metadata_advanced.json", root / VITRINA,
    )
    for table in (catalog, gold, weak, test):
        table["listing_id"] = table.listing_id.astype(int)
        table["seller_id"] = table.seller_id.astype(int)
    gold = gold.sort_values("listing_id").reset_index(drop=True)
    weak = weak.sort_values("closed_at", kind="stable").reset_index(drop=True)
    assert len(gold) == 300 and len(weak) == 5827 and len(test) == 14974
    candidate = challenger.build_candidates({}, 0, 42)[0]
    assert candidate.name == RECIPE and candidate.as_dict() == original_report["selected_candidate"]
    metadata = parquet(root / VITRINA / "listings.parquet", ["listing_id", "surveys_json"])
    metadata["listing_id"] = metadata.listing_id.astype(int)
    answered = metadata.set_index("listing_id").surveys_json.fillna("[]").map(
        lambda s: min((x["answered_at"] for x in json.loads(s) if x.get("answered_at")), default=None))
    answered = pd.to_datetime(answered, format="mixed")
    for table in (gold, weak):
        table["answered_at"] = table.listing_id.map(answered)

    assignments = []
    for seed in range(42, 52):
        folds = gold[["listing_id", "seller_id"]].assign(fold=0)
        splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for fold, (_, valid) in enumerate(splitter.split(gold, gold.is_deal, gold.seller_id), 1):
            folds.loc[valid, "fold"] = fold
        assignments.append(folds.assign(seed=seed))
    digest = hashlib.sha256(pd.concat(assignments).to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    if digest != "535c061f153657a362add55a4226d94cf621dd996ac00d8083301a1b92fdae22":
        raise ValueError("Grouped fold assignments differ from the A2 notebook.")
    env = notebook_source(root)
    train_base = parquet(work / RELEASE / "features.parquet", ["listing_id", *env["BASE_FIELDS"]])
    train_base["listing_id"] = train_base.listing_id.astype(int)
    a2_table = catalog[["listing_id"]].join(train_base.set_index("listing_id"), on="listing_id", validate="one_to_one")
    a2_table = a2_table.set_index("listing_id", verify_integrity=True)
    semantic_fields = []
    stored_grouped = stored_temporal = None
    if args.reference_dir:
        stored_grouped = reference_predictions(args.reference_dir / "oof_predictions.csv", 3000, "grouped")
        stored_temporal = reference_predictions(args.reference_dir / "temporal_predictions.csv", 50, "temporal")
        mode = "archived_a2_e5"
    else:
        mode = "a2_e5_rebuild" if args.e5_model else "lexical_control"
        messages = parquet(root / VITRINA / "messages.parquet",
                           ["listing_id", "chat_number", "message_number", "author", "text", "listing_period"])
        messages["listing_id"] = messages.listing_id.astype(int)
        valid = catalog.loc[catalog.dates_swapped.ne(1), "listing_id"]
        messages = env["prepare_semantic_messages"](messages[messages.listing_period.isna() & messages.listing_id.isin(valid)])
        if args.e5_model:
            env["encode_windows"] = lambda windows, encoder, extra: encode_local(windows, extra, args.e5_model, args.threads)
            semantic = env["compute_semantic_features"](messages, a2_table.index, "e5")
            semantic_fields = [f"e5_{field}" for field in env["SEMANTIC_FEATURES"]]
        else:
            semantic = lexical_features(env, messages, a2_table.index)
            semantic_fields = list(semantic.columns)
        a2_table = a2_table.join(semantic[semantic_fields], validate="one_to_one")
        assert np.isfinite(a2_table[semantic_fields]).all().all()

    def weak_for(cutoff):
        if cutoff is None:
            return weak
        return weak.loc[weak.closed_at.lt(cutoff) & weak.answered_at.lt(cutoff) & weak.dates_swapped.ne(1)]

    def fit_ranker(train, query, cutoff):
        train_ids, query_ids = train.listing_id, query.listing_id
        assert not (set(train.seller_id) & set(query.seller_id))
        allowed = weak_for(cutoff)
        allowed = allowed.loc[~allowed.seller_id.isin(query.seller_id)].sort_values("listing_id")
        teacher_fields = env["TEACHER_FIELDS"]
        fields = teacher_fields + semantic_fields
        teacher = env["build_teacher"](teacher_fields)
        if semantic_fields:
            teacher.named_steps["columntransformer"].transformers.append(("semantic", env["StandardScaler"](), semantic_fields))
        teacher.fit(a2_table.loc[allowed.listing_id, fields], allowed.weak_label.astype(int))
        student_fields = env["STUDENT_FIELDS"]
        x = env["student_features"](a2_table.loc[train_ids], teacher, fields)
        student = env["build_teacher"](student_fields).fit(x[student_fields], train.is_deal)
        x = env["student_features"](a2_table.loc[query_ids], teacher, fields)
        return student.predict_proba(x[student_fields])[:, 1]

    def cv_splits(table, count, seed):
        return StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(table, table.is_deal, table.seller_id)

    def challenger_predict(train, query, seed, cutoff):
        held = query.seller_id.to_numpy()
        assert not (set(train.seller_id) & set(held))
        weak_allowed = weak_for(cutoff)
        # The validation threshold is chosen on three training-only grouped folds.
        probabilities = np.empty(len(train))
        for n, (fit, valid) in enumerate(cv_splits(train, 3, seed)):
            excluded = np.union1d(held, train.iloc[valid].seller_id)
            probabilities[valid], _ = challenger.fit_stacked_predict(
                candidate, {}, train.iloc[fit], weak_allowed, train.iloc[valid], excluded,
                cutoff, {}, args.threads, seed + 17 * (n + 1), 3,
            )
        _, masks = challenger.base.category_masks(train)
        threshold, _ = challenger.base.best_threshold(train.is_deal.to_numpy(), probabilities, masks)
        p, _ = challenger.fit_stacked_predict(
            candidate, {}, train, weak_allowed, query, held, cutoff, {}, args.threads, seed + 97, 3,
        )
        return p, p >= threshold

    parts = []
    for seed in range(42, 52):
        for fold, (fit, valid) in enumerate(cv_splits(gold, 5, seed), 1):
            train, query = gold.iloc[fit], gold.iloc[valid]
            p, y = challenger_predict(train, query, seed * 100 + fold, None)
            if stored_grouped is None:
                r = fit_ranker(train, query, None)
            else:
                ref = stored_grouped.loc[(seed, fold)].loc[query.listing_id]
                np.testing.assert_array_equal(ref.is_deal, query.is_deal)
                np.testing.assert_array_equal(ref.seller_id, query.seller_id)
                r = ref.deal_probability.to_numpy()
            parts.append(make_frame(query, p, y, r).assign(seed=seed, fold=fold, protocol="grouped"))
        print(f"{mode} · seed {seed}", flush=True)

    ordered = gold.loc[gold.dates_swapped.ne(1)].sort_values("closed_at", kind="stable")
    test_counts = (50,) if stored_temporal is not None else (150, 100, 50)
    for n in test_counts:
        query = ordered.iloc[-n:][:50]
        cutoff = query.closed_at.min()
        train = ordered.loc[ordered.closed_at.lt(cutoff) & ~ordered.seller_id.isin(query.seller_id)
                            & (ordered.answer.eq(MISSING) | ordered.answered_at.lt(cutoff))]
        archived = n == 50 and set(holdout.index) == set(query.listing_id)
        p, y = challenger_predict(train, query, 26000 + n, cutoff)
        if stored_temporal is None:
            r = fit_ranker(train, query, cutoff)
        else:
            ref = stored_temporal.loc[query.listing_id]
            np.testing.assert_array_equal(ref.is_deal, query.is_deal)
            np.testing.assert_array_equal(ref.seller_id, query.seller_id)
            r = ref.deal_probability.to_numpy()
        parts.append(make_frame(query, p, y, r).assign(seed=42, fold=n, protocol="temporal_strict"))
        if archived:
            past = holdout.loc[query.listing_id]
            np.testing.assert_array_equal(past.true_label, query.is_deal)
            parts.append(make_frame(query, past.probability.to_numpy(), past.prediction.to_numpy(), r)
                         .assign(seed=42, fold=n, protocol="temporal_archived_challenger"))
    joined = pd.concat(parts, ignore_index=True)
    assert not joined.duplicated(["protocol", "seed", "listing_id"]).any()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    joined.to_csv(out / "paired_predictions.csv", index=False)
    records = []
    keys = ["challenger", "ranker_threshold", *(f"quota_mix_{a:g}" for a in ALPHAS)]
    for (protocol, seed), frame in joined.groupby(["protocol", "seed"]):
        scored = {key: metrics(frame, key) for key in keys}
        for key in keys:
            if key.startswith("quota_"):
                assert abs(scored[key]["cat_share_mae"] - scored["challenger"]["cat_share_mae"]) < 1e-12
            records.append(dict(protocol=protocol, seed=seed, variant=key, **scored[key]))
    scores = pd.DataFrame(records)
    scores.to_csv(out / "metrics.csv", index=False)
    summary = scores.groupby(["protocol", "variant"])[["score", "f1", "cat_share_mae", "changed"]].mean()
    summary.to_csv(out / "summary.csv")
    print(summary.round(4).to_string(), flush=True)

    reference = pd.read_csv(root / "challenger_submission.csv").set_index("listing_id", verify_integrity=True)
    y = reference.loc[test.listing_id].is_deal.to_numpy(dtype=int)
    p = original.loc[test.listing_id]
    np.testing.assert_array_equal(y, p.is_deal_threshold.to_numpy())
    if args.catalogue:
        supplied = pd.read_csv(args.catalogue).set_index("listing_id", verify_integrity=True)
        r = supplied.loc[test.listing_id].deal_probability.to_numpy()
    elif not args.reference_dir:
        # Deployment allows seller overlap with the labeled catalogue; fits cannot drop seller
        # rows only at inference, so use the same frozen model trained on gold and weak for all.
        allowed = weak.sort_values("listing_id")
        fields = env["TEACHER_FIELDS"] + semantic_fields
        teacher = env["build_teacher"](env["TEACHER_FIELDS"])
        teacher.named_steps["columntransformer"].transformers.append(("semantic", env["StandardScaler"](), semantic_fields))
        teacher.fit(a2_table.loc[allowed.listing_id, fields], allowed.weak_label.astype(int))
        x = env["student_features"](a2_table.loc[gold.listing_id], teacher, fields)
        student = env["build_teacher"](env["STUDENT_FIELDS"]).fit(x[env["STUDENT_FIELDS"]], gold.is_deal)
        x = env["student_features"](a2_table.loc[test.listing_id], teacher, fields)
        r = student.predict_proba(x[env["STUDENT_FIELDS"]])[:, 1]
    else:
        return
    assert np.isfinite(r).all() and ((0 <= r) & (r <= 1)).all()
    target = test[["listing_id"]].assign(deal_probability=r)
    target.to_csv(out / "ranker_catalogue_probabilities.csv", index=False)
    for a in ALPHAS:
        new_y = quota_result(y, p.deal_probability.to_numpy(), r, a, test.category_for_score.to_numpy(), test.listing_id.to_numpy())
        name = f"submission_{mode}_ranking_{a:g}.csv"
        test[["listing_id"]].assign(is_deal=new_y).to_csv(out / name, index=False)
        print(name, int((y != new_y).sum()), int(new_y.sum()), flush=True)



def export_submission(root, experiment, output, mode="a2_e5_rebuild"):
    listings = pd.read_csv(root / "data/listings.csv", usecols=["listing_id", "category"]).drop_duplicates()
    verified = pd.read_csv(root / "data/verified.csv", usecols=["listing_id"]).drop_duplicates()
    challenger = pd.read_csv(root / "challenger_submission.csv")
    assert listings.listing_id.is_unique and verified.listing_id.is_unique and challenger.listing_id.is_unique
    hidden_ids = listings.loc[~listings.listing_id.isin(verified.listing_id), "listing_id"]
    assert len(listings) == 15274 and len(hidden_ids) == 14974 and len(verified) == 300
    assert set(challenger.listing_id) == set(hidden_ids)

    summary = pd.read_csv(experiment / "summary.csv").pivot(index="variant", columns="protocol", values="score")
    # Choose by pooled temporal score, then grouped score. Prefer the smaller perturbation on a tie.
    options = {alpha: summary.loc[f"quota_mix_{alpha:g}"] for alpha in ALPHAS}
    alpha = max(options, key=lambda a: (options[a]["temporal_strict"], options[a]["grouped"], -a))
    variant = f"quota_mix_{alpha:g}"
    hidden = pd.read_csv(experiment / f"submission_{mode}_ranking_{alpha:g}.csv")
    assert hidden.listing_id.is_unique and set(hidden.listing_id) == set(hidden_ids)
    compared = listings.merge(challenger, on="listing_id", validate="one_to_one").merge(
        hidden, on="listing_id", validate="one_to_one", suffixes=("_challenger", "_hybrid")
    )
    label_columns = ["is_deal_challenger", "is_deal_hybrid"]
    assert compared[label_columns].isin([0, 1]).all().all()
    totals = compared.groupby("category", dropna=False)[label_columns].sum()
    assert totals.is_deal_challenger.equals(totals.is_deal_hybrid)
    missing = compared.loc[compared.category.isna(), label_columns]
    assert missing.is_deal_challenger.equals(missing.is_deal_hybrid)

    paired = pd.read_csv(experiment / "paired_predictions.csv", usecols=["protocol", "seed", "listing_id", variant])
    known = paired.loc[paired.protocol.eq("grouped") & paired.seed.eq(42), ["listing_id", variant]]
    known = known.rename(columns={variant: "is_deal"})
    assert len(known) == len(verified) and known.listing_id.is_unique and set(known.listing_id) == set(verified.listing_id)
    submission = pd.concat([hidden, known], ignore_index=True).sort_values("listing_id")
    assert list(submission.columns) == ["listing_id", "is_deal"]
    assert submission.listing_id.is_unique and set(submission.listing_id) == set(listings.listing_id)
    assert submission.is_deal.isin([0, 1]).all()
    result = {
        "mode": mode,
        "ranker_weight": alpha,
        "rows": len(submission),
        "evaluated_rows": len(hidden),
        "predicted_deals_on_evaluated_rows": int(hidden.is_deal.sum()),
        "changes_on_evaluated_rows": int(compared.is_deal_challenger.ne(compared.is_deal_hybrid).sum()),
        "grouped_score": float(options[alpha]["grouped"]),
        "grouped_challenger_score": float(summary.loc["challenger", "grouped"]),
        "temporal_score": float(options[alpha]["temporal_strict"]),
        "temporal_challenger_score": float(summary.loc["challenger", "temporal_strict"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False)
    output.with_suffix(".json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--weights", type=Path, help="Directory with the local E5 weights and tokenizer")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    weights = (args.weights or root).resolve()
    if not (weights / "model.safetensors").is_file() and args.weights is None:
        weights = root / "e5_small_fd1525a"
    required = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")
    if not all((weights / name).is_file() for name in required):
        parser.error(f"Incomplete E5 snapshot: {weights}")
    output = root / "submission_challenger_e5"
    settings = SimpleNamespace(root=root, output=output, reference_dir=None, e5_model=weights,
                               lexical_control=False, catalogue=None, threads=args.threads)
    with tempfile.TemporaryDirectory() as scratch, threadpool_limits(limits=args.threads):
        run(settings, Path(scratch))
    export_submission(root, output, output / "submission.csv")


if __name__ == "__main__":
    main()
