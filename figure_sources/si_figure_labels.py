"""Render ancillary displays from archived numbers with unambiguous stack names."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import t


def draw_ancillary(data, out):
    names = {"LGB": "LightGBM", "RF": "RF", "XGB": "XGBoost",
             "RF+LGB": "RF+LightGBM", "X-ERD": "Three-base stack"}
    plt.rcParams.update({"font.size": 11, "legend.fontsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False})


    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(out / filename, dpi=250)
        plt.close(fig)


    thresholds = pd.read_csv(data / "threshold_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, measure, label in zip(axes, ("recall", "fpr"), ("Recall", "False-positive rate")):
        for key in ["LGB", "RF+LGB", "X-ERD"]:
            for split, style, split_name in (("validation", "-", "validation"),
                                             ("test_descriptive", "--", "test")):
                values = thresholds[(thresholds.model == key) & (thresholds.split == split)]
                ax.plot(values.theta, values[measure], style, label=f"{names[key]} ({split_name})")
        ax.set(xlabel="Threshold", ylabel=label)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "threshold_stability.png")

    comparisons = json.loads((data / "cv_summary.json").read_text())["fpr"]["comparisons"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, stats in enumerate(comparisons.values()):
        halfwidth = t.ppf(0.975, 49) * (1 / 50 + 1 / 4) ** 0.5 * stats["sd_difference"] * 100
        ax.errorbar(stats["mean_difference"] * 100, i, xerr=halfwidth, fmt="o", color="#245e7c")
    ax.axvline(0, color="black", ls="--", lw=1)
    ax.set(yticks=range(len(comparisons)), yticklabels=[names[name] for name in comparisons],
           xlabel="Three-base stack minus comparator FPR (percentage points)",
           title="Approximate 95% corrected repeated-CV intervals")
    save(fig, "cv_corrected.png")

    years = json.loads((data / "temporal_strict.json").read_text())["years"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, measure, label in zip(axes, ("recall", "fpr"), ("Recall", "False-positive rate")):
        for key in ("LGB", "RF+LGB", "X-ERD"):
            ax.plot(list(years), [100 * row[key][measure] for row in years.values()],
                    "o-", label=names[key])
        ax.set(xlabel="Held-out first-submission year", ylabel=label + " (%)")
        ax.grid(alpha=0.2)
        ax.legend()
    save(fig, "temporal_strict.png")

    corruption = pd.read_csv(data / "corruption_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, measure, label in zip(axes, ("recall", "fpr"), ("Recall", "False-positive rate")):
        for key in ("RF", "XGB", "LGB", "RF+LGB", "X-ERD"):
            rows = corruption[(corruption.model == key) & corruption.scenario.isin(
                ["drop10", "drop20", "drop30"])].sort_values("scenario")
            ax.errorbar([10,20,30], rows[measure + "_mean"] * 100,
                        yerr=rows[measure + "_sd"] * 100, marker="o", label=names[key])
        ax.set(xlabel="Per-indicator dropout (%)", ylabel=label + " (%)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    save(fig, "corruption.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True,
                        help="Root of the X-ERD repository or extracted software release")
    parser.add_argument("--out", type=Path, required=True,
                        help="Destination directory for the rendered PNG figures")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    draw_ancillary(args.repository / "X_ERD_Reviewer_Revision/results", out)


if __name__ == "__main__":
    main()
