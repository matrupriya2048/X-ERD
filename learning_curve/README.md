# Target-data learning curve

This companion analysis refits the RF + LightGBM model with raw-feature passthrough as the number of EN2025 development reports varies. It uses the archived 634/283 development/holdout partition. Every fit includes 3,905 MLRan source records and 182 Nunes benign development records. All EN2025 reports carry the publisher's benign label. Recall is measured on 58 ransomware reports collected separately by Zirari et al.

Three seeded permutations of the 634 development reports define nested samples of 25, 50, 100, 200 and 400. For each fit the chosen records are restored to archive order. The shared endpoints at 0 and 634 each need one fit. The base models, five grouped stacking folds, training weights, logistic head and 0.50 threshold follow the archived adaptation recipe. The seven sizes and three subset seeds are recorded in the protocol. The official MLRan test set is outside this evaluation.

## Results

| EN2025 development reports | Fits | EN2025 false alerts / 283 | Zirari detections / 58 |
|---:|---:|---:|---:|
| 0 | 1 | 148 | 55 |
| 25 | 3 | 1, 1, 2 | 55, 55, 55 |
| 50 | 3 | 1, 1, 1 | 55, 55, 55 |
| 100 | 3 | 1, 1, 1 | 55, 55, 55 |
| 200 | 3 | 1, 1, 1 | 55, 55, 55 |
| 400 | 3 | 1, 1, 1 | 55, 55, 55 |
| 634 | 1 | 1 | 55 |

The same EN2025 holdout and the same Zirari records are scored at every size. The observed subset range describes variation in development-set membership. Each binomial interval describes the report-level proportion of one fit on one cohort. The EN2025 holdout was previously inspected with earlier models and contains repeated feature vectors. The limited number of permutations and collectors constrains inference about the number of reports another collection would require.

## Reproduce

Obtain the archived X-ERD v0.4.2 source at DOI `10.5281/zenodo.24190787` (GitHub tag v0.4.2, commit `053c811a769ec28b33f0d8dfe861a389de380b38`). Put this companion directory under its root as `learning_curve/`. The root also contains `X_ERD_Reviewer_Revision/` and `X_ERD_Evidence_Followup/`.

Two upstream MLRan inputs are required under `X_ERD_Reviewer_Revision/data/mlran/`. The public MLRan record is `https://zenodo.org/records/23403681`. The release's `X_ERD_Reviewer_Revision/config/data_sources.json` lists the URLs and original SHA-256 checksums. All other experiment inputs are in the v0.4.2 source release. To acquire just these two files, run the following from the root in a POSIX shell with Python 3.11.

```bash
python - <<'PY'
import json, sys
from pathlib import Path
root = Path("X_ERD_Reviewer_Revision")
sys.path.insert(0, str(root / "scripts"))
from prepare_data import fetch
spec = json.loads((root / "config/data_sources.json").read_text())["files"]
for name in ("mlran/MLRan_X_train_RFE.csv", "mlran/mlran_dataset_metadata.csv"):
    item = spec[name]
    fetch(item["url"], root / "data" / name, item["sha256"])
PY
```

The reported run used the project's Linux image `xerd-primary-pair:0.4.2` (local image ID `sha256:7f2c02869f1dde98d83f7ae707132f67fd6b446cbfa0a0cb53deeaa7c59ed695`). The same scientific dependencies are installed by the base Dockerfile in the release. A minimal reproduction uses that base image and imports the four required project modules from the read-only repository mount.

```bash
docker build -t xerd-learning-curve-runtime X_ERD_Reviewer_Revision
mkdir curve-repeat
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/repo:ro" -v "$PWD/curve-repeat:/results" \
  --entrypoint python xerd-learning-curve-runtime \
  /repo/learning_curve/run_curve.py --repository /repo --out /results
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/repo:ro" --entrypoint python xerd-learning-curve-runtime \
  /repo/learning_curve/verify_curve.py --repository /repo --results /repo/curve-repeat
```

The input and library versions are in `results/protocol.json`. With the project dependencies already installed in a local Python 3.11 environment, the equivalent commands are `python learning_curve/run_curve.py --repository . --out curve-repeat` and `python learning_curve/verify_curve.py --repository . --results curve-repeat`. Choose an empty output directory for a new run.

## Outputs

- `results/subset_order.csv` gives the report path, vector digest and rank for each permutation. The first *n* rows by rank for a seed give the exact membership at size *n*.
- `results/predictions.csv` contains all 5,797 report scores and thresholded decisions from 17 fits, with cohort and report identifiers.
- `results/per_fit.csv` gives counts and two-sided exact 95% binomial intervals for each of the two outcomes in every fit. `results/summary.csv` gives the median and range across fits at each size.
- `results/learning_curve.pdf` draws the medians and individual trajectories. Vertical bars at the two shared endpoints show the per-fit binomial intervals. All sizes are equally spaced on the horizontal axis.
- `results/endpoint_check.json` compares every full-size prediction to the v0.4.2 exports. `results/verification.json` records report, vector and overlapping-sample checks. The verifier can regenerate it with `--write-report FILE`.
- `results/reproduction.json` records the separate Docker rerun using the public-release files and freshly acquired MLRan inputs. `SHA256SUMS.txt` lists checksums of this companion's files.
