"""Method agreement: how similar are two methods' gene rankings for same drug and fold?

Froma ssignemnt:
  Jaccard : overlap of the two top-k gene lists (shared genes / all genes in either list)
  Spearman  : rank correlation of |score| across all genes

Both rankings come from the same fold: 
direct and ridge from that fold's training cells
SHAP from that fold's model on its held-out cells
Results are averaged over folds, then over drugs

"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import RESULTS
from explainers.ranking_utils import load_setup, load_ranking, N_FOLDS

METHODS = ["direct", "ridge", "gnn", "mlp"]
KS = [10, 25, 50]
OUT = RESULTS / "metrics"

# precompute what the comparisons need from (5, V, G) scores.
def prepare(scores):
    a = np.abs(scores)
    top = np.argsort(-a, axis=-1)[..., :max(KS)]   
    r = rankdata(a, axis=-1)                         
    z = (r - r.mean(axis=-1, keepdims=True)) / r.std(axis=-1, keepdims=True)
    return top, z


def compare(top_a, z_a, top_b, z_b):
    out = {}
    for k in KS:
        shared = len(np.intersect1d(top_a[:k], top_b[:k]))
        out[f"jaccard@{k}"] = shared / (2 * k - shared)
    out["spearman"] = float(np.mean(z_a * z_b))  
    return out


def main():
    genes, drugs, _, _ = load_setup()
    G = len(genes)

    # load every ranking once
    data = {}
    for method in METHODS:
        for drug in drugs:
            loaded = load_ranking(method, drug, genes)
            if loaded is not None:
                scores, variants = loaded
                data.setdefault(method, {})[drug] = (*prepare(scores), variants)
    print("rankings found:", {m: len(d) for m, d in data.items()})

    rows = []
    for m_a, m_b in combinations(data, 2):
        both = [d for d in drugs if d in data[m_a] and d in data[m_b]]
        for i, drug in enumerate(both):
            other = both[(i + 1) % len(both)]
            top_a, z_a, var_a = data[m_a][drug]
            top_b, z_b, var_b = data[m_b][drug]
            top_o, z_o, _ = data[m_b][other]
            for f in range(N_FOLDS):
                for va, label_a in enumerate(var_a):
                    for vb, label_b in enumerate(var_b):
                        same = compare(top_a[f, va], z_a[f, va], top_b[f, vb], z_b[f, vb])
                        base = compare(top_a[f, va], z_a[f, va], top_o[f, vb], z_o[f, vb])
                        rows.append({"method_a": m_a, "variant_a": label_a, "method_b": m_b,
                                     "variant_b": label_b, "drug": drug, "fold": f, **same,
                                     **{f"baseline_{k}": v for k, v in base.items()}})
    per = pd.DataFrame(rows)

    # average over folds within a drug, then over drugs
    keys = ["method_a", "variant_a", "method_b", "variant_b"]
    metrics = [c for c in per.columns if c not in keys + ["drug", "fold"]]
    per_drug = per.groupby(keys + ["drug"])[metrics].mean()
    summary = per_drug.groupby(keys)[metrics].mean().reset_index()
    summary.insert(4, "n_drugs", per_drug.groupby(keys).size().values)
    # expected Jaccard for two random top-k lists out of G genes
    for k in KS:
        overlap = k * k / G
        summary[f"random_jaccard@{k}"] = overlap / (2 * k - overlap)

    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "method_agreement_per_drug.csv", index=False)
    summary.to_csv(OUT / "method_agreement.csv", index=False)
    cols = keys + ["jaccard@10", "baseline_jaccard@10", "jaccard@50", "baseline_jaccard@50",
                   "spearman", "baseline_spearman"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
