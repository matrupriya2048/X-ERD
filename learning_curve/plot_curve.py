"""Draw the two prespecified outcomes directly from the per-fit counts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


def plot(per_fit, filename):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42})
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), layout="constrained")
    cohorts = [("EN2025", "A   EN2025 benign reports", "False-alert rate (%)", "#216681", (0,65)),
               ("Zirari", "B   Zirari ransomware reports", "Recall (%)", "#984a22", (80,100))]
    for ax, (cohort, title, ylabel, color, limits) in zip(axes, cohorts):
        rates = per_fit.loc[per_fit.cohort.eq(cohort)].pivot(index="target_n", columns="subset", values="rate") * 100
        sizes = rates.index.tolist()
        x = np.arange(len(sizes))
        intermediate = rates.drop(columns="shared")
        for repeat in intermediate:
            path = intermediate[repeat].fillna(rates.shared)
            ax.plot(x, path, color=color, linewidth=.8, alpha=.42)
            ax.scatter(x[1:-1], path.iloc[1:-1], s=12, color=color, alpha=.48)
        medians = rates.median(axis=1)
        ax.plot(x, medians, color=color, linewidth=1.8, marker="o", markersize=4, zorder=3)
        endpoints = per_fit.loc[per_fit.cohort.eq(cohort) & per_fit.subset.eq("shared")].sort_values("target_n")
        down = (endpoints.rate - endpoints.ci95_low) * 100
        up = (endpoints.ci95_high - endpoints.rate) * 100
        ax.errorbar(x[[0,-1]], endpoints.rate*100, yerr=[down,up], fmt="none", ecolor=color,
                    linewidth=1.1, capsize=3, zorder=2)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, pad=9)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [str(size) for size in sizes])
        ax.set_xlabel("EN2025 development reports")
        ax.grid(axis="y", color="#dce2e4", linewidth=.65)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(length=3, color="#607176")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_ylim(*limits)
        if cohort == "EN2025":
            ax.annotate("148/283", (0,medians.iloc[0]), xytext=(9,0), textcoords="offset points", va="center", color=color)
            ax.annotate("1–2/283", (1,medians.iloc[1]), xytext=(3,8), textcoords="offset points", color=color)
            ax.annotate("1/283", (6,medians.iloc[-1]), xytext=(-6,8), textcoords="offset points", color=color, ha="right")
        else:
            ax.annotate("55/58 at every size", (3,medians.iloc[3]), xytext=(0,8),
                        textcoords="offset points", ha="center", color=color)
    fig.savefig(filename, bbox_inches="tight", metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("counts", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    plot(pd.read_csv(args.counts, dtype={"subset":str}), args.destination)
