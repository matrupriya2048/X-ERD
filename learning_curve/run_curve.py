"""Refit the archived RF+LightGBM adaptation at seven target-data budgets."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


SIZES = (0, 25, 50, 100, 200, 400, 634)
SEEDS = (20261205, 20261206, 20261207)
THRESHOLD = 0.5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fit_predict(X, y, domain, groups, targets, feature_ids):
    from xerd.models import bases
    from primary_pair import probabilities

    weights = np.where(domain == 0, 1., 3.)
    strata = np.where(domain == 0, y, domain + 1)
    oof = np.full((len(y), 2), np.nan)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    names = ("RF", "LGB")
    for train, valid in splitter.split(X, strata, groups):
        assert not set(groups[train]).intersection(groups[valid])
        for j, name in enumerate(names):
            model = bases(jobs=4)[name]
            model.fit(X[train], y[train], sample_weight=weights[train])
            oof[valid, j] = model.predict_proba(X[valid])[:, 1]
    assert np.isfinite(oof).all()
    meta = LogisticRegression(C=10., solver="lbfgs", max_iter=2000, random_state=42)
    meta.fit(np.column_stack([oof, X]), y, sample_weight=weights)
    models = {}
    for name in names:
        models[name] = bases(jobs=4)[name].fit(X, y, sample_weight=weights)
    fit = {"base": models, "meta": meta, "passthrough": True, "feature_ids": feature_ids}
    return {name: probabilities(fit, matrix) for name, matrix in targets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path,
                        help="v0.4.2 repository root with the acquired MLRan files")
    parser.add_argument("--out", required=True, type=Path, help="new or empty output directory")
    args = parser.parse_args()
    root, out = args.repository.resolve(), args.out
    if out.exists() and any(out.iterdir()):
        raise ValueError("Select an empty output directory for this run.")
    out.mkdir(exist_ok=True, parents=True)
    revision = root / "X_ERD_Reviewer_Revision"
    followup = root / "X_ERD_Evidence_Followup"
    sys.path[:0] = [str(revision / "src"), str(followup)]
    from xerd.io import features, labels

    data = revision / "data/mlran"
    old = followup / "multicollection"
    files = {
        "source": data / "MLRan_X_train_RFE.csv",
        "metadata": data / "mlran_dataset_metadata.csv",
        "nunes": revision / "results/remediation/development_vectors.csv",
        "zirari": revision / "results/remediation/ransomware_vectors.csv",
        "en": followup / "closure_results/en2025_translated_vectors.csv",
        "partition": old / "protocol.json",
        "original_fit": followup / "train_multicollection_pair.py",
        "base_models": revision / "src/xerd/models.py",
        "inference": followup / "primary_pair.py",
        "io": revision / "src/xerd/io.py",
        "reference_en": old / "en_retrospective_holdout_predictions.csv",
        "reference_zirari": old / "prior_zirari_ransomware_predictions.csv",
    }
    protocol = json.loads(files["partition"].read_text())
    assert sha(files["en"]) == protocol["en_vectors_sha256"]
    source = pd.read_csv(files["source"])
    cols, X_source = features(source)
    y_source = labels(source)
    md5 = pd.read_csv(files["metadata"]).set_index("sample_id").loc[source.sample_id, "md5"].str.lower()
    nunes = pd.read_csv(files["nunes"])
    en = pd.read_csv(files["en"]).set_index("source_path", verify_integrity=True)
    zircon = pd.read_csv(files["zirari"]).set_index("source_path", verify_integrity=True)
    dev = en.loc[protocol["train_paths"], cols]
    holdout = en.loc[protocol["test_paths"], cols]
    assert (len(cols), len(source), len(nunes), len(dev), len(holdout), len(zircon)) == (483, 3905, 182, 634, 283, 58)
    assert (nunes.y_true == 0).all()
    assert dev.index.is_unique and holdout.index.is_unique and set(dev.index).isdisjoint(holdout.index)
    assert len(dev) + len(holdout) == len(en)
    dev_hash = np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in dev.to_numpy(dtype=np.int8)])
    test_hash = {hashlib.sha256(row.tobytes()).hexdigest() for row in holdout.to_numpy(dtype=np.int8)}
    assert set(dev_hash).isdisjoint(test_hash)
    targets = {"EN2025": holdout.to_numpy(), "Zirari": zircon[cols].to_numpy()}
    ids = {"EN2025": holdout.index, "Zirari": zircon.index}
    ref = {"EN2025": files["reference_en"], "Zirari": files["reference_zirari"]}
    inputs = {str(p.relative_to(root)).replace("\\", "/"): sha(p) for p in files.values()}
    write_json(out / "protocol.json", {
        "base_release": "v0.4.2", "sizes": SIZES, "intermediate_subset_seeds": SEEDS,
        "sampling": "Three nested uniform permutations of individual development reports, restored to archived order before fitting. Shared endpoints fitted once.",
        "threshold": THRESHOLD, "source_n": len(source), "nunes_n": len(nunes),
        "en2025_holdout_n": len(holdout), "zirari_ransomware_n": len(zircon),
        "fit": protocol["model"], "en2025_holdout_type": "retrospective, publisher-labeled benign",
        "unit": "one report", "intervals": "per-fit two-sided exact binomial 95% intervals; intermediate spread is the observed min/max across subset permutations, no pooling",
        "evaluation_scope": "Two separately collected endpoints; no CAPE ransomware recall measurement. The official MLRan test set is not read or scored.",
        "input_sha256": inputs, "run_script_sha256": sha(Path(__file__)),
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {n: importlib.metadata.version(n) for n in ["numpy","pandas","scipy","scikit-learn","xgboost","lightgbm","matplotlib","threadpoolctl"]},
    })
    perm = {seed: np.random.default_rng(seed).permutation(len(dev)) for seed in SEEDS}
    pd.DataFrame([{"seed":seed, "rank":rank, "source_path":dev.index[i], "vector_sha256":dev_hash[i]}
                  for seed, indices in perm.items() for rank,i in enumerate(indices, 1)]).to_csv(out/"subset_order.csv", index=False)
    counts, predictions, comparison = [], [], {}
    base_matrix = np.vstack([X_source, nunes[cols].to_numpy()])
    base_y = np.r_[y_source, np.zeros(len(nunes), int)]
    base_domain = np.r_[np.zeros(len(source), int), np.ones(len(nunes), int)]
    base_group = np.r_[md5.to_numpy(), "Nunes:" + nunes.md5.str.lower().to_numpy()]
    for size in SIZES:
        endpoint = size in (0, len(dev))
        for seed in ([None] if endpoint else SEEDS):
            sel = np.arange(size) if endpoint else np.sort(perm[seed][:size])
            groups = np.r_[base_group, np.char.add("CAPEvector:", dev_hash[sel])]
            pr = fit_predict(np.vstack([base_matrix, dev.to_numpy()[sel]]),
                             np.r_[base_y, np.zeros(size, int)],
                             np.r_[base_domain, np.full(size, 2, int)], groups, targets, cols)
            for name, probs in pr.items():
                detected = probs >= THRESHOLD
                positives, n = int(detected.sum()), len(probs)
                rate = positives / n
                ci = binomtest(positives, n).proportion_ci(.95, method="exact")
                run = "shared" if endpoint else str(seed)
                counts.append(dict(target_n=size, subset=run, cohort=name, events=positives, denominator=n,
                                   rate=rate, ci95_low=ci.low, ci95_high=ci.high))
                label = int(name == "Zirari")
                predictions.append(pd.DataFrame({"target_n":size, "subset":run, "cohort":name,
                    "source_path":ids[name].to_numpy(), "y_true":label, "probability":probs, "detected":detected.astype(int)}))
                if size == len(dev):
                    archive = pd.read_csv(ref[name])
                    assert len(archive) == n and (archive.y_true == label).all()
                    diff = float(np.max(np.abs(archive.probability.to_numpy() - probs)))
                    label_diff = int(np.sum((archive.probability.to_numpy() >= THRESHOLD) != detected))
                    comparison[name] = {"n":n, "binary_disagreements":label_diff,
                                        "maximum_absolute_probability_difference":diff}
            print(f"Completed {size} {seed or 'shared'}; false alarms {counts[-2]['events']}/283, detections {counts[-1]['events']}/58", flush=True)
    per_fit = pd.DataFrame(counts)
    per_fit.to_csv(out / "per_fit.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    summary = per_fit.groupby(["target_n", "cohort"], as_index=False).agg(
        fits=("subset", "size"), denominator=("denominator","first"), median_events=("events","median"),
        min_events=("events","min"), max_events=("events","max"), median_rate=("rate","median"),
        min_rate=("rate","min"), max_rate=("rate","max"))
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "endpoint_check.json", comparison)
    if any(r["binary_disagreements"] for r in comparison.values()):
        raise RuntimeError(f"Archived endpoint decisions differ: {comparison}")
    if any(r["maximum_absolute_probability_difference"] > 1e-7 for r in comparison.values()):
        print(f"Endpoint probabilities differ across executions: {comparison}", flush=True)
    from plot_curve import plot
    plot(per_fit, out / "learning_curve.pdf")


if __name__ == "__main__":
    main()
