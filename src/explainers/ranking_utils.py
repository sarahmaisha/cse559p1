"""Shared helpers for the ranking

File formats - placed in results/ folder:

  rankings/<method>/<drug>.npz        real rankings, one per fold
      scores : (5, G) or (5, V, G)    importance per gene; V = variants (e.g. 10 tail sizes for direct)
      genes  : (G,)                    gene symbols, same order as the last axis of scores

  null_rankings/<method>/<drug>.npz   rankings after shuffling responses
      scores : (S, G)                  one ranking per shuffle
      folds  : (S,)                    which fold each shuffle was trained / explained on
      genes  : (G,)

  null_ranks/<method>/<drug>.npz      shuffled rankings already reduced to best ranks (direct, ridge)
      exact, related : (S, V)          best rank of any target / any related gene
      folds          : (S,)

  data/final/<method>_target_rankings.json   the team's SHAP rankings (used if there is no npz)
      {drug_id: [genes, most important first]}  one ranking per drug from the all-data model;
                                                  it is repeated for every fold

"""
import json

import numpy as np
import pandas as pd

from config import RESULTS, PROJECT_ROOT

# file names
ANALYSIS = RESULTS / "analysis"
RANKINGS = RESULTS / "rankings"
NULL_RANKINGS = RESULTS / "null_rankings"
NULL_RANKS = RESULTS / "null_ranks"
JSON_RANKINGS = PROJECT_ROOT / "data" / "final"

N_FOLDS = 5

_json_cache = {}


def load_setup():
    info = json.load(open(ANALYSIS / "drug_genes.json"))
    drugs = pd.read_csv(ANALYSIS / "analysis_drugs.csv")["drug"].tolist()
    shuffle_drugs = pd.read_csv(ANALYSIS / "shuffle_drugs.csv")["drug"].tolist()
    drug_genes = {int(d): v for d, v in info["drugs"].items()}
    return info["genes"], drugs, shuffle_drugs, drug_genes

# Find indices of genes in a list
def gene_index(genes, names):
    pos = {g: i for i, g in enumerate(genes)}
    return np.array([pos[n] for n in names if n in pos], dtype=int)

# Align scores to the panel genes, reordering or dropping as needed
def align(scores, file_genes, genes):
    file_genes = [str(g).split()[0] for g in file_genes]
    if file_genes == list(genes):
        return scores
    idx = gene_index(file_genes, genes)
    if len(idx) != len(genes):
        raise ValueError("ranking file is missing panel genes")
    return scores[..., idx]

# best-ranked gene among positions idx
def best_rank(scores, idx):
    if len(idx) == 0:
        return np.full(scores.shape[:-1], np.nan)
    a = np.abs(scores)
    best = a[..., idx].max(axis=-1, keepdims=True)
    return (a > best).sum(axis=-1) + 1.0

#  Best target rank and best related-gene rank for one drug's scores
def best_ranks(scores, genes, drug_genes, drug):
    t = gene_index(genes, drug_genes[drug]["targets"])
    r = gene_index(genes, drug_genes[drug]["related"])
    return best_rank(scores, t), best_rank(scores, r)

# {drug: ordered gene list} from data/final/<method>_target_rankings.json, or {} if there is no file
def load_json_rankings(method):
    if method not in _json_cache:
        path = JSON_RANKINGS / f"{method}_target_rankings.json"
        rankings = json.load(open(path)) if path.exists() else {}
        _json_cache[method] = {int(d): [str(g).split()[0] for g in order] for d, order in rankings.items()}
    return _json_cache[method]

# Turn an ordered gene list into scores aligned to the panel: 1 for the top gene, falling to 1/G for the last
def scores_from_order(order, genes):
    if sorted(order) != sorted(genes):
        raise ValueError("ranking genes differ from the panel genes")
    pos = {g: i for i, g in enumerate(order)}
    return np.array([1 - pos[g] / len(genes) for g in genes])

# Real rankings as (5, V, G) plus variant labels.
# Uses the per-fold npz if there is one, otherwise the JSON ranking repeated for every fold.
def load_ranking(method, drug, genes):
    path = RANKINGS / method / f"{drug}.npz"
    if not path.exists():
        order = load_json_rankings(method).get(drug)
        if order is None:
            return None
        scores = np.tile(scores_from_order(order, genes), (N_FOLDS, 1))
        return scores[:, None, :], ["-"]
    f = np.load(path)
    scores = align(f["scores"], f["genes"], genes)
    if scores.ndim == 2:                       # ridge / SHAP: one ranking per fold
        scores = scores[:, None, :]
    # direct measurement has one variant per tail size; everything else has a single variant
    variants = [f"{x:.2f}" for x in f["fracs"]] if "fracs" in f else ["-"]
    return scores, variants

# Null best ranks
def load_null_ranks(method, drug, genes, drug_genes):
    path = NULL_RANKS / method / f"{drug}.npz"
    if path.exists():
        f = np.load(path)
        return f["exact"], f["related"], f["folds"]
    path = NULL_RANKINGS / method / f"{drug}.npz"
    if path.exists():
        f = np.load(path)
        scores = align(f["scores"], f["genes"], genes)[:, None, :]     # (S, 1, G)
        exact, related = best_ranks(scores, genes, drug_genes, drug)
        return exact, related, f["folds"]
    return None
