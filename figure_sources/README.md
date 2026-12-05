# Figures for the cross-collection evaluation

Run these commands from the root of the extracted X-ERD release. Both scripts read archived results and write PNG files to the directory supplied with `--out`. They can also run from another working directory if the repository and script paths are supplied explicitly.

```sh
python figure_sources/main_figures.py --repository . --out rendered/main
python figure_sources/si_figure_labels.py --repository . --out rendered/supplement
```

| Display | Output | Inputs within the release |
| --- | --- | --- |
| Main Fig. 1, fitted models and evaluation design | `architecture_revision.png` | Schematic of the protocol |
| Main Fig. 4, three external endpoints | `final_pair_external_validation.png` | EN2025, Nunes and Zirari per-report scores in `X_ERD_Evidence_Followup/multicollection/` |
| Fig. S5, validation and descriptive test threshold curves | `threshold_stability.png` | `X_ERD_Reviewer_Revision/results/threshold_curves.csv` |
| Fig. S6, corrected FPR differences | `cv_corrected.png` | `X_ERD_Reviewer_Revision/results/cv_summary.json` |
| Fig. S7, strict chronological evaluation | `temporal_strict.png` | `X_ERD_Reviewer_Revision/results/temporal_strict.json` |
| Fig. S10, common-mask corruption sensitivity | `corruption.png` | `X_ERD_Reviewer_Revision/results/corruption_summary.csv` |

For the new target-data learning curve (main Fig. 5), use the plotting script and per-fit counts in `learning_curve/`.

The submitted PNGs were reproduced on Windows with Python 3.11.9, Matplotlib 3.10.9 (Agg, bundled DejaVu Sans, FreeType 2.6.1), NumPy 2.4.4, pandas 3.0.3, SciPy 1.17.1 and Pillow 12.2.0. Font, renderer and library differences can change rasterization across platforms. `pixel_checksums.json` lists the dimensions and SHA-256 of the uncompressed, row-major RGBA pixels for each image. In Python, compute the corresponding hash with `hashlib.sha256(Image.open(path).convert("RGBA").tobytes()).hexdigest()`, using `PIL.Image`.
