"""Target recovery: does each method put the drug's target (or a related gene) in its top k?
Chance, by two ways:
  uniform  - if the top k were k random genes
  shuffle  - pooled over drugs: for each shuffle s, the fraction of drugs with a hit in their shuffled
             ranking; p = how often a shuffle's rate is at least the real rate (+1 smoothing).

Output two tables:
  target_recovery_all.csv           all analysis drugs; null from whatever drugs have shuffles
  target_recovery_shuffle_drugs.csv only the 25 shuffle drugs, so all methods use the same drugs

Needs results/rankings/<method>/ (+ null_ranks/ or null_rankings/), analysis_setup should be ran first before this!!
"""
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from config import RESULTS
from explainers.ranking_utils import (load_setup, load_ranking, load_null_ranks, best_ranks, N_FOLDS)

METHODS = ["direct", "ridge", "gnn", "mlp"]
KS = [10, 25, 50]
OUT = RESULTS / "metrics"

# One row per method / variant / drug / fold with the best target and related-gene rank.
def real_ranks(genes, drugs, drug_genes):
    rows = []
    for method in METHODS:
        for drug in drugs:
            loaded = load_ranking(method, drug, genes)
            if loaded is None:
                continue
            scores, variants = loaded               
            exact, related = best_ranks(scores, genes, drug_genes, drug)
            for f in range(N_FOLDS):
                for v, variant in enumerate(variants):
                    # v = column of this variant in the null arrays
                    rows.append({"method": method, "variant": variant, "v": v, "drug": drug, "fold": f,
                                 "exact_rank": exact[f, v], "related_rank": related[f, v]})
    return pd.DataFrame(rows)


def null_ranks(genes, drugs, drug_genes):
    nulls = {}
    for method in METHODS:
        for drug in drugs:
            loaded = load_null_ranks(method, drug, genes, drug_genes)
            if loaded is not None:
                nulls.setdefault(method, {})[drug] = loaded[:2]
    return nulls


def uniform_chance(n_genes, set_sizes, k):
    # P(at least one of n special genes among k random genes), averaged over drugs
    return float(np.mean([1 - hypergeom.pmf(0, n_genes, n, k) for n in set_sizes]))


def pooled_null(null_by_drug, drugs, v, k, real_rate, which):
    have = [d for d in drugs if d in null_by_drug]
    if not have:
        return np.nan, np.nan, 0, 0
    S = min(null_by_drug[d][which].shape[0] for d in have)    
    hits = np.stack([null_by_drug[d][which][:S, v] <= k for d in have])
    rate_per_shuffle = hits.mean(axis=0)                      
    p = (1 + np.sum(rate_per_shuffle >= real_rate)) / (1 + S)
    return rate_per_shuffle.mean(), p, len(have), S


def summarize(real, nulls, drug_genes, n_genes, drugs):
    rows = []
    real = real[real["drug"].isin(drugs)]
    for (method, variant, v), g in real.groupby(["method", "variant", "v"], sort=False):
        null_by_drug = nulls.get(method, {})
        g_drugs = sorted(g["drug"].unique())
        # drug-level best rank = median over that drug's 5 folds
        per_drug_rank = g.groupby("drug")["exact_rank"].median()

        for k in KS:
            row = {"method": method, "variant": variant, "k": k, "n_drugs": len(g_drugs),
                   "median_best_target_rank": per_drug_rank.median()}
            for name, col, which, key in [("exact", "exact_rank", 0, "targets"),
                                          ("adjacent", "related_rank", 1, "related")]:
                # real hit rate on all drugs, and on just the drugs that have a null (for the p-value)
                hit = g[col] <= k
                row[f"{name}_hit_rate"] = hit.mean()
                have = [d for d in g_drugs if d in null_by_drug]
                real_on_null_drugs = hit[g["drug"].isin(have)].mean() if have else np.nan
                null_rate, p, n_null, S = pooled_null(null_by_drug, g_drugs, v, k, real_on_null_drugs, which)
                row[f"{name}_null_rate"] = null_rate
                row[f"{name}_p"] = p
                row[f"{name}_uniform_chance"] = uniform_chance(
                    n_genes, [len(drug_genes[d][key]) for d in g_drugs], k)
            row["n_null_drugs"], row["n_shuffles"] = n_null, S
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    genes, drugs, shuffle_drugs, drug_genes = load_setup()
    real = real_ranks(genes, drugs, drug_genes)
    nulls = null_ranks(genes, drugs, drug_genes)
    print("rankings found:", real.groupby("method")["drug"].nunique().to_dict())
    print("nulls found:   ", {m: len(d) for m, d in nulls.items()})

    OUT.mkdir(parents=True, exist_ok=True)
    real.to_csv(OUT / "target_ranks.csv", index=False)
    for name, subset in [("all", drugs), ("shuffle_drugs", shuffle_drugs)]:
        table = summarize(real, nulls, drug_genes, len(genes), subset)
        table.to_csv(OUT / f"target_recovery_{name}.csv", index=False)
        print(f"\n== {name} ({len(subset)} drugs)")
        cols = ["method", "variant", "k", "exact_hit_rate", "exact_null_rate", "exact_p",
                "adjacent_hit_rate", "adjacent_null_rate", "adjacent_p", "median_best_target_rank"]
        print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
