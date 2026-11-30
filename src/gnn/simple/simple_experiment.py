"""Does the STRING network help predict drug response?
Ridge vs. GCN without edges vs. GCN with STRING edges, on the same folds."""
import io, contextlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr, wilcoxon

from graph import load_gene_order, load_edges, build_edge_index
from data import load_tables, get_drug_rows, prepare_fold, standardize
from model import GeneGCN
from train import fit, predict

import os
DATA = Path("data/real_v3/curated_data")
FOLDS_FILE = "fold_assignments_team.csv"
EDGE_SCALE = 1000.0
SEEDS = [0]                                   # add 1, 2 to measure run-to-run noise
GCN_KW = dict(emb=8, hidden=16, dropout=0.3, skip=True)          # one fixed setting (as in v3)
FIT_KW = dict(lr=1e-3, weight_decay=1e-4, max_epochs=200, patience=10)
GCN_MODELS = {"gcn_no_edges": 2.0, "gcn_string": 0.75}           # edge cutoff; 2.0 removes every edge
CUTOFF_SWEEP = []                             # optional, e.g. [0.15, 0.3, 0.5, 0.7, 0.9]
OUT = Path(os.environ.get("OUT", "results/simple"))
MIN_CELL_LINES = int(os.environ["MIN_CELL_LINES"]) if os.environ.get("MIN_CELL_LINES") else None  # None = drug_list.csv
MAX_DRUGS = int(os.environ["MAX_DRUGS"]) if os.environ.get("MAX_DRUGS") else None                # small test runs
CHUNK = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))     # which slice of drugs this job runs
N_CHUNKS = int(os.environ.get("N_CHUNKS", 1))             # how many jobs the drugs are split across

def pick_drugs(responses):
    if MIN_CELL_LINES is None:
        drugs = pd.read_csv(DATA / "drug_list.csv")["drug"].tolist()
    else:
        n = responses.groupby("drug").size()
        drugs = sorted(n[n >= MIN_CELL_LINES].index)
    drugs = drugs[CHUNK::N_CHUNKS]          # job k gets drugs k, k+N, k+2N, ...
    return drugs[:MAX_DRUGS] if MAX_DRUGS else drugs

def inner_split(X, y, seed, val_frac=0.2):
    """Random 20% of the training cell lines for early stopping (never the test fold)."""
    order = np.random.default_rng(seed).permutation(len(X))
    n_val = int(len(X) * val_frac)
    return X[order[n_val:]], y[order[n_val:]], X[order[:n_val]], y[order[:n_val]]

def main():
    genes, idx = load_gene_order(DATA / "CellLinesLandmarkGenes.csv")
    edge_index, edge_weight = build_edge_index(load_edges(DATA / "interaction_edges.json", idx))
    edge_weight = edge_weight / EDGE_SCALE
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    gcn_runs = {**GCN_MODELS, **{f"gcn_cutoff_{c}": c for c in CUTOFF_SWEEP}}

    parts = []
    for drug in pick_drugs(responses):
        df = get_drug_rows(drug, responses, folds)
        for fold in sorted(df["fold"].unique()):
            X_out, y_out, X_te, y_te = prepare_fold(drug, fold, expr, responses, folds)
            cells = df.loc[df["fold"] == fold, "cell_line"].to_numpy()
            def record(model, seed, y_pred):
                parts.append(pd.DataFrame({"model": model, "seed": seed, "drug": drug, "fold": fold,
                                           "cell_line": cells, "y_true": y_te.numpy(), "y_pred": y_pred}))

            # 1. ridge: all training cell lines, alpha tuned internally
            Xs, Xt, _, _ = standardize(X_out, X_te)
            ridge = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Xs.numpy(), y_out.numpy())
            record("ridge", 0, ridge.predict(Xt.numpy()))

            # 2-3. GCNs: identical except for the edges
            for seed in SEEDS:
                X_in, y_in, X_val, y_val = inner_split(X_out, y_out, seed)
                X_in, X_val, mu, sd = standardize(X_in, X_val)
                X_te_s = (X_te - mu) / sd
                for name, cutoff in gcn_runs.items():
                    torch.manual_seed(seed)
                    model = GeneGCN(edge_index, edge_weight, n_genes=len(genes),
                                    edge_weight_threshold=cutoff, **GCN_KW)
                    with contextlib.redirect_stdout(io.StringIO()):     # hide fit's per-run print
                        model, _ = fit(model, X_in, y_in, X_val, y_val, **FIT_KW)
                    record(name, seed, predict(model, X_te_s))
            print(f"drug {drug} fold {fold} done")

    preds = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    preds.to_csv(OUT / f"predictions_chunk{CHUNK}.csv", index=False)
    if N_CHUNKS == 1:
        summarize(preds)

def summarize(preds):
    per_fold = (preds.groupby(["model", "seed", "drug", "fold"])
                     .apply(lambda g: spearmanr(g.y_true, g.y_pred).statistic).rename("spearman")
                     .reset_index().groupby(["model", "drug", "fold"]).spearman.mean().reset_index())
    per_fold.to_csv(OUT / "spearman_per_fold.csv", index=False)
    table = per_fold.pivot_table(index="drug", columns="model", values="spearman", aggfunc="mean")
    table.round(3).to_csv(OUT / "spearman_by_drug.csv")
    print(table.round(3))
    diff = table["gcn_string"] - table["gcn_no_edges"]
    print(f"\nGCN with STRING minus without edges: mean {diff.mean():+.3f}, better on {(diff > 0).sum()} of {len(diff)} drugs")
    if len(diff) >= 10:
        print("Wilcoxon signed-rank p =", round(wilcoxon(diff).pvalue, 4))

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":      # combine all chunk files, then summarize
        files = sorted(OUT.glob("predictions_chunk*.csv"))
        preds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        preds.to_csv(OUT / "predictions.csv", index=False)
        print(f"merged {len(files)} chunk files, {preds.drug.nunique()} drugs")
        summarize(preds)
    else:
        main()