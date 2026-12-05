"""Count archived evaluation protocols that scored fitted models on the official split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def audit(root):
    revision = Path("X_ERD_Reviewer_Revision/results")
    evidence = Path("X_ERD_Evidence_Followup/multicollection")
    exports = {
        "Source benchmark": revision / "test_predictions.csv",
        "Published-method comparisons": revision / "extended/published_predictions.csv",
        "Training-selected stack": revision / "extended/optimized_test_predictions.csv",
        "Source passthrough": revision / "extended/residual_test_predictions.csv",
        "Nunes adaptation": revision / "remediation/official_test_predictions.csv",
        "Final adapted pair": evidence / "official_reused_regression_predictions.csv",
    }
    stages = []
    labels, ids = None, None
    for title, relative in exports.items():
        path = root / relative
        with path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        observed = [int(row["y_true"]) for row in rows]
        if labels is None:
            labels = observed
            ids = [row["sample_id"] for row in rows]
            assert len(set(ids)) == len(labels) == 975 and sum(labels) == 465
        assert labels == observed
        if "sample_id" in rows[0]:
            assert ids == [row["sample_id"] for row in rows]
        else:
            # train_multicollection_pair.py explicitly scores ds.Xt in official order.
            assert relative == evidence / "official_reused_regression_predictions.csv"
        scores = [key for key in rows[0] if key not in ("y_true", "sample_id")]
        assert all(0 <= float(row[k]) <= 1 for row in rows for k in scores)
        stages.append({"stage": title, "file": relative.as_posix(), "records": len(rows),
                       "scores": scores, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for title, filename in (("Reduced feature refits", "artifact_ablation.json"),
                            ("Tabular neural control", "neural_control.json")):
        path = root / revision / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        if filename == "artifact_ablation.json":
            metrics = [m for name in ("no_strings", "no_strings_or_two_dlls")
                       for m in data["results"][name]["metrics"].values()]
            assert len(metrics) == 14
        else:
            metrics = data["runs"]
            assert sorted(m["seed"] for m in metrics) == list(range(5))
        for result in metrics:
            assert result["fp"] + result["tn"] == 510 and result["fn"] + result["tp"] == 465
        stages.append({"stage": title, "file": (revision / filename).as_posix(), "records": 975,
                       "full_split_metric_rows": len(metrics),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return {"documented_stage_lower_bound": len(stages),
            "unit": "One archived fitted-model evaluation protocol, grouping its models and seeds",
            "scope": "Excludes repeated executions, threshold and calibration analyses, masking, explanation and reproduction checks. An exhaustive lifetime invocation count is unavailable.",
            "stages": stages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="Extracted X-ERD v0.4.2 archive")
    args = parser.parse_args()
    print(json.dumps(audit(args.repository), indent=2))
