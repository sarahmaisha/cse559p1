"""Figures for the simple experiment: does the STRING network help predict drug response?

Reads <RESULTS>/spearman_by_drug.csv (one row per drug, one column per model) and writes:
  results/figures/simple_scatter.{pdf,png}     paired per-drug Spearman: STRING vs no edges, ridge vs STRING
  results/figures/simple_differences.{pdf,png} distribution of the per-drug differences
  results/metrics/simple_controls.csv          the 6 control drugs x 3 models (for the LaTeX table)

Usage (from the repo root):
  uv run --with matplotlib python src/gnn/simple/plot_simple.py [results/simple_full]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/simple_full")
FIG_DIR = Path("results/figures")
METRICS_DIR = Path("results/metrics")

CONTROLS = {1909: "Venetoclax", 1017: "Olaparib", 1558: "Lapatinib",
            1507: "Ruxolitinib", 1054: "Palbociclib", 1593: "Entinostat"}
LABELS = {"gcn_no_edges": "GCN, no edges", "gcn_string": "GCN + STRING", "ridge": "Ridge"}

# colors (checked for colorblind separation): blue = all drugs, orange = controls / second comparison
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
})


def compare(d, a, b):
    """Per-drug difference a - b, with a one-line summary (mean, how many drugs a wins, Wilcoxon p)."""
    diff = d[a] - d[b]
    p = wilcoxon(diff).pvalue
    text = f"mean Δ = {diff.mean():+.3f}\n{LABELS[a]} better on {(diff > 0).sum()}/{len(diff)}\nWilcoxon p = {p:.1g}"
    return diff, text


def paired_panel(ax, d, x, y, lims, note):
    """One dot per drug; dots on the dashed line = both models equally good on that drug."""
    ctrl = d["drug"].isin(CONTROLS)
    ax.plot(lims, lims, ls="--", lw=1, color=MUTED, zorder=1)
    ax.scatter(d.loc[~ctrl, x], d.loc[~ctrl, y], s=14, color=BLUE, alpha=0.55, lw=0, zorder=2, label="drug")
    ax.scatter(d.loc[ctrl, x], d.loc[ctrl, y], s=36, color=ORANGE, edgecolor="white", lw=0.8, zorder=3,
               label="control drug")
    ax.set(xlim=lims, ylim=lims, aspect="equal",
           xlabel=f"{LABELS[x]} (Spearman ρ)", ylabel=f"{LABELS[y]} (Spearman ρ)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(0.04, 0.96, note, transform=ax.transAxes, va="top", ha="left", fontsize=8, color=INK_2)


def plot_scatter(d):
    vals = d[list(LABELS)].to_numpy()
    lims = (np.floor(vals.min() * 20) / 20, np.ceil(vals.max() * 20) / 20)   # same axes on both panels
    _, note_a = compare(d, "gcn_string", "gcn_no_edges")
    _, note_b = compare(d, "ridge", "gcn_string")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True)
    paired_panel(axes[0], d, "gcn_no_edges", "gcn_string", lims, note_a)
    paired_panel(axes[1], d, "gcn_string", "ridge", lims, note_b)
    axes[0].set_title("A. Does the network help the GCN?", loc="left", fontsize=10)
    axes[1].set_title("B. GCN + STRING vs. ridge", loc="left", fontsize=10)
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, "simple_scatter")


def plot_differences(d):
    diff_net, _ = compare(d, "gcn_string", "gcn_no_edges")
    diff_ridge, _ = compare(d, "ridge", "gcn_string")
    bins = np.arange(-0.12, 0.32, 0.01)

    # two stacked panels on the same x-axis, so the distributions don't hide each other
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.2), sharex=True, constrained_layout=True)
    panels = [(diff_net, BLUE, "A. Adding the network: GCN + STRING − GCN, no edges"),
              (diff_ridge, ORANGE, "B. Ridge − GCN + STRING")]
    for ax, (diff, color, title) in zip(axes, panels):
        ax.hist(diff, bins=bins, color=color, edgecolor="white", lw=0.8)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.text(0.98, 0.9, f"mean {diff.mean():+.3f}, median {diff.median():+.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK_2)
        ax.set_ylabel("Number of drugs")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[1].set_xlabel("Per-drug difference in Spearman ρ  (> 0: first model better)")
    save(fig, "simple_differences")


def controls_table(d):
    t = d[d["drug"].isin(CONTROLS)].copy()
    t.insert(1, "name", t["drug"].map(CONTROLS))
    t = t.rename(columns=LABELS)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(METRICS_DIR / "simple_controls.csv", index=False)
    print(t.to_string(index=False))


def save(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", FIG_DIR / f"{stem}.pdf/.png")


if __name__ == "__main__":
    d = pd.read_csv(RESULTS / "spearman_by_drug.csv")
    print(f"{len(d)} drugs from {RESULTS}")
    plot_scatter(d)
    plot_differences(d)
    controls_table(d)
