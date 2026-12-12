"""Report tables for target recovery and method agreement, aggregated over drugs.

Reads results/metrics/target_recovery_all.csv, target_ranks.csv and method_agreement.csv,
so run target_recovery and method_agreement first. Direct measurement uses one tail size.

Output (results/metrics/):
  target_recovery_table.csv      per method: % of drugs with a target / related gene in the top 10, 25, 50
                                 and the median best target rank, plus a random-ranking row.
                                 * = p < 0.05 against chance: the shuffle null for direct and ridge; for the
                                 SHAP rankings (one all-data ranking, no shuffle null) a random ranking, i.e.
                                 P(at least this many drugs hit) with each drug's chance from the hypergeometric.
  target_recovery_controls.csv   best target rank (median over folds) for the 6 control drugs
  agreement_spearman_matrix.csv  mean Spearman between rankings
  agreement_jaccard_matrix.csv   mean Jaccard of the top 10, 25, 50 genes
                                 matrices: upper triangle = same drug; lower triangle (in parentheses) =
                                 the same pair of methods on different drugs (baseline)

Run:  cd src && uv run python -m explainers.aggregate_results [direct_tail]     (default 0.05)
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from config import RESULTS
from explainers.ranking_utils import ANALYSIS

DIRECT_TAIL = sys.argv[1] if len(sys.argv) > 1 else "0.05"
OUT = RESULTS / "metrics"
KS = [10, 25, 50]
ALPHA = 0.05

# report order
METHODS = ["gnn", "mlp", "ridge", "direct"]
SHORT = {"gnn": "GNN", "mlp": "MLP", "ridge": "Ridge", "direct": "Direct"}
LONG = {"gnn": "SHAP (GNN)", "mlp": "SHAP (MLP)", "ridge": "Ridge",
        "direct": f"Direct ({float(DIRECT_TAIL) * 100:g}% tail)"}
CONTROLS = {1909: "Venetoclax (BCL2) +", 1558: "Lapatinib (EGFR/ERBB2) +", 1507: "Ruxolitinib (JAK1/2) +",
            1017: "Olaparib (PARP1/2) +", 1054: "Palbociclib (CDK4/6) -", 1593: "Entinostat (HDAC1/3) -"}


def keep_tail(df, method_col="method", variant_col="variant"):
    return df[(df[method_col] != "direct") | (df[variant_col] == DIRECT_TAIL)]


def random_ranking_p(n_hits, set_sizes, n_genes, k):
    """P(X >= n_hits), X = number of drugs with a hit if every ranking were random (Poisson-binomial)."""
    dist = np.array([1.0])
    for n in set_sizes:
        p = 1 - hypergeom.pmf(0, n_genes, n, k)
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[int(round(n_hits)):].sum())


def triple(values, stars=None):
    stars = stars or [False] * len(values)
    return ", ".join(f"{100 * v:.1f}" + ("*" if s else "") for v, s in zip(values, stars))


def target_recovery_table(drug_genes, n_genes):
    rec = keep_tail(pd.read_csv(OUT / "target_recovery_all.csv", dtype={"variant": str}))
    ranks = keep_tail(pd.read_csv(OUT / "target_ranks.csv", dtype={"variant": str}))

    rows = []
    for method in METHODS:
        r = rec[rec["method"] == method].set_index("k").loc[KS]
        row = {"Method": LONG[method]}
        for name, col, key, rank_col in [("Target in top k (%)", "exact", "targets", "exact_rank"),
                                         ("Related gene in top k (%)", "adjacent", "related", "related_rank")]:
            if r[f"{col}_null_rate"].notna().all():           # shuffle null exists
                p = r[f"{col}_p"].tolist()
            else:                                              # same ranking every fold -> 0/1 hit per drug
                g = ranks[ranks["method"] == method]
                drugs = sorted(g["drug"].unique())
                sizes = [len(drug_genes[d][key]) for d in drugs]
                p = [random_ranking_p((g[rank_col] <= k).groupby(g["drug"]).mean().sum(), sizes, n_genes, k)
                     for k in KS]
            row[name] = triple(r[f"{col}_hit_rate"].tolist(), [x < ALPHA for x in p])
        row["Median best target rank"] = f"{r['median_best_target_rank'].iloc[0]:.0f}"
        rows.append(row)

    chance = rec[rec["method"] == "ridge"].set_index("k").loc[KS]       # same drugs for every method
    rows.append({"Method": "Random ranking",
                 "Target in top k (%)": triple(chance["exact_uniform_chance"].tolist()),
                 "Related gene in top k (%)": triple(chance["adjacent_uniform_chance"].tolist()),
                 "Median best target rank": "-"})
    return pd.DataFrame(rows).rename(columns=lambda c: c if "top k" not in c else c.replace("top k", "top 10, 25, 50"))


def controls_table():
    ranks = keep_tail(pd.read_csv(OUT / "target_ranks.csv", dtype={"variant": str}))
    best = ranks[ranks["drug"].isin(CONTROLS)].groupby(["drug", "method"])["exact_rank"].median().unstack()
    best = best.loc[list(CONTROLS), METHODS].round().astype(int)
    best.index = [CONTROLS[d] for d in best.index]
    return best.rename(columns=SHORT).rename_axis("Drug (target) control").reset_index()


def agreement_matrices():
    s = pd.read_csv(OUT / "method_agreement.csv", dtype={"variant_a": str, "variant_b": str})
    s = keep_tail(keep_tail(s, "method_a", "variant_a"), "method_b", "variant_b")
    pair = {}
    for _, r in s.iterrows():
        pair[(r["method_a"], r["method_b"])] = pair[(r["method_b"], r["method_a"])] = r

    spearman = lambda r, base: f"{r['baseline_spearman' if base else 'spearman']:.2f}"
    jaccard = lambda r, base: ", ".join(f"{r[('baseline_' if base else '') + f'jaccard@{k}']:.3f}".lstrip("0")
                                        for k in KS)
    out = []
    for cell, diagonal in [(spearman, "1.0"), (jaccard, "1, 1, 1")]:
        m = pd.DataFrame(index=[SHORT[x] for x in METHODS], columns=[SHORT[x] for x in METHODS], dtype=object)
        for i, a in enumerate(METHODS):
            for j, b in enumerate(METHODS):
                if i == j:
                    m.iloc[i, j] = diagonal
                elif i < j:
                    m.iloc[i, j] = cell(pair[(a, b)], base=False)
                else:
                    m.iloc[i, j] = f"({cell(pair[(a, b)], base=True)})"
        out.append(m.rename_axis("").reset_index())
    random_j = ", ".join(f"{s[f'random_jaccard@{k}'].iloc[0]:.3f}".lstrip("0") for k in KS)
    return out[0], out[1], random_j


def main():
    info = json.load(open(ANALYSIS / "drug_genes.json"))
    drug_genes = {int(d): v for d, v in info["drugs"].items()}

    tables = {"target_recovery_table": target_recovery_table(drug_genes, len(info["genes"])),
              "target_recovery_controls": controls_table()}
    spearman, jaccard, random_j = agreement_matrices()
    tables["agreement_spearman_matrix"] = spearman
    tables["agreement_jaccard_matrix"] = jaccard

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string(index=False)}")
    print(f"\n* p < {ALPHA}: shuffle null (Ridge, Direct) or random ranking (SHAP). Direct tail = {DIRECT_TAIL}.")
    print("Matrices: upper = same drug, lower (in parentheses) = different drugs. "
          f"Random Jaccard@10, 25, 50 = {random_j}.")


if __name__ == "__main__":
    main()
