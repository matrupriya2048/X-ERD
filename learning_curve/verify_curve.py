"""Check exported per-report decisions, counts, subset membership and endpoint alignment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--write-report", type=Path, help="optional verification receipt")
    args = parser.parse_args()
    root, out = args.repository, args.results
    protocol = json.loads((out / "protocol.json").read_text())
    for relative, expected in protocol["input_sha256"].items():
        assert sha(root / relative) == expected, relative
    assert sha(Path(__file__).with_name("run_curve.py")) == protocol["run_script_sha256"]
    follow = root / "X_ERD_Evidence_Followup"
    rev = root / "X_ERD_Reviewer_Revision"
    original = json.loads((follow / "multicollection/protocol.json").read_text())
    en = pd.read_csv(follow/"closure_results/en2025_translated_vectors.csv").set_index("source_path")
    columns = [c for c in en if c.isdigit()]
    training = pd.read_csv(rev/"data/mlran/MLRan_X_train_RFE.csv")
    nunes = pd.read_csv(rev/"results/remediation/development_vectors.csv")
    zirari = pd.read_csv(rev/"results/remediation/ransomware_vectors.csv").set_index("source_path")
    dev, held = en.loc[original["train_paths"]], en.loc[original["test_paths"]]
    def vector_hashes(frame):
        return [hashlib.sha256(row.tobytes()).hexdigest() for row in frame[columns].to_numpy(dtype=np.int8)]
    hashes = {cohort:set(vector_hashes(frame)) for cohort,frame in
              [("MLRan",training),("Nunes",nunes),("EN development",dev),("EN holdout",held),("Zirari",zirari)]}
    for target in ("EN holdout", "Zirari"):
        for source in ("MLRan","Nunes","EN development"):
            assert hashes[target].isdisjoint(hashes[source]), (target,source)
    orders = pd.read_csv(out/"subset_order.csv")
    sizes = [0,25,50,100,200,400,634]
    seeds = [20261205,20261206,20261207]
    assert protocol["sizes"] == sizes and protocol["intermediate_subset_seeds"] == seeds
    assert orders.shape[0] == 3*634 and set(orders.seed) == set(seeds)
    path_hashes = dict(zip(dev.index,vector_hashes(dev)))
    diagnostic = {}
    for seed,g in orders.groupby("seed"):
        g = g.sort_values("rank")
        assert list(g["rank"]) == list(range(1,635)) and list(g.source_path.map(path_hashes)) == list(g.vector_sha256)
        perm = np.random.default_rng(seed).permutation(len(dev))
        assert list(g.source_path) == list(dev.index[perm])
        size25 = g.head(25).vector_sha256.value_counts()
        diagnostic[str(seed)] = {"unique_vectors": len(size25), "largest_vector_group":int(size25.max())}
    p = pd.read_csv(out/"predictions.csv", dtype={"subset":str})
    fits = pd.read_csv(out/"per_fit.csv", dtype={"subset":str}).set_index(["target_n","subset","cohort"])
    s = pd.read_csv(out/"summary.csv").set_index(["target_n","cohort"])
    assert fits.index.is_unique and s.index.is_unique
    assert len(p) == 17*(283+58) and len(fits) == 34 and len(s) == 14
    for (size,cohort), frame in p.groupby(["target_n","cohort"]):
        ids = original["test_paths"] if cohort == "EN2025" else list(zirari.index)
        required = {"shared"} if size in (0,634) else {str(seed) for seed in seeds}
        assert set(frame.subset) == required
        events = []
        for subset,rows in frame.groupby("subset"):
            vals = rows.probability.to_numpy()
            assert np.isfinite(vals).all() and (vals >= 0).all() and (vals <= 1).all()
            assert list(rows.source_path) == ids and (rows.y_true == (cohort == "Zirari")).all()
            decisions = vals >= .5
            assert np.array_equal(decisions, rows.detected)
            n,k = len(vals),int(decisions.sum())
            events.append(k)
            record = fits.loc[size,subset,cohort]
            ci = binomtest(k,n).proportion_ci(.95,method="exact")
            assert [record.denominator,record.events] == [n,k]
            assert np.allclose([record.rate,record.ci95_low,record.ci95_high], [k/n,ci.low,ci.high],atol=1e-14,rtol=0)
            if size == 634:
                ref = "en_retrospective_holdout" if cohort == "EN2025" else "prior_zirari_ransomware"
                pub = pd.read_csv(follow/"multicollection"/(ref+"_predictions.csv"))
                assert np.array_equal(pub.probability >= .5,decisions)
                assert np.allclose(pub.probability,vals,atol=1e-7,rtol=0)
        a = s.loc[size,cohort]
        assert [a.fits,a.median_events,a.min_events,a.max_events] == [len(events),np.median(events),min(events),max(events)]
        assert np.allclose([a.median_rate,a.min_rate,a.max_rate],np.array([np.median(events),min(events),max(events)])/len(ids))
    print(f"Verified {len(p)} sample decisions, 34 cohort-specific fit summaries and 14 across-fit summaries.")
    print("EN2025 development and holdout unique vectors:", len(hashes["EN development"]),len(hashes["EN holdout"]))
    print("No evaluation vector matched any training vector across MLRan, Nunes or EN2025.")
    print("Full-size decisions and probabilities agree with archived predictions (absolute probability tolerance 1e-7).")
    if args.write_report:
        counts = {}
        for cohort,frame in [("EN2025_development",dev),("EN2025_holdout",held),("Zirari",zirari)]:
            v = pd.Series(vector_hashes(frame)).value_counts()
            counts[cohort] = {"reports":len(frame), "unique_vectors":len(v), "largest_vector_group":int(v.max())}
        z = p.loc[p.cohort.eq("Zirari")].groupby("source_path").detected.nunique()
        report = {"verified_per_report_decisions":len(p), "verified_cohort_by_fit_results":len(fits),
                  "verified_cohort_by_size_summaries":len(s), "exact_vector_counts":counts,
                  "size_25_by_subset_seed":diagnostic,
                  "training_evaluation_exact_vector_overlaps_all_cohort_pairs":0,
                  "zirari_reports_changing_binary_decision_across_fits":int((z > 1).sum()),
                  "verified_endpoint":json.loads((out/"endpoint_check.json").read_text())}
        args.write_report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
