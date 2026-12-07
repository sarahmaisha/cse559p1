import pandas as pd
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize, get_drug_targets
from gnn.run_gnn import FOLDS_FILE, MODEL_DIR
from gnn.metrics import precision_recall_f

from .gene_gradient_explainer import GeneGradientExplainer

K_VALUES = [25,50,100]

def run_shap():

    # Get the list of genes
    expr = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", index_col=0)
    genes = expr.columns.to_list()
    genes = [gene.split()[0].strip() for gene in genes]

    # Get the drug targets
    drug_targets_df = get_drug_targets()

    cols = [
        'Drug_ID',
        'Num_targets',
        *(f"Top-{k}-hits" for k in K_VALUES),
        *(metric for k in K_VALUES for metric in (f'{k}-Precision', f'{k}-Recall', f'{k}-F-score'))
    ]
    results = pd.DataFrame(columns=cols)

    for drug_row in drug_targets_df.itertuples():
        drug_id = drug_row.DRUG_ID

        # For this drug, get the targets
        drug_targets = drug_row.MAPPED_TARGET.split(",")

        # Get the total number of SHAP hits for top-k features for k = 25,50,100
        hits = run_shap_for_drug(drug_id, drug_targets, genes)
        precision, recall, f_score = [precision_recall_f(num_hits, k-num_hits, len(drug_targets)-num_hits) for k, num_hits in zip(K_VALUES, hits)]
        results = pd.concat(results,pd.DataFrame([
            {
            'Drug_ID': drug_id,
            **{f"Top-{k}-hits": hits[k] for k in K_VALUES},
            'Num_targets': len(drug_targets),
            **{
                f'{hits[k]}-Hits': hits[k] for k in K_VALUES
            },
            **{
                metric_name: metric_val
                for k in K_VALUES
                    for metric_name, metric_val in [
                        (f'{k}-Precision', precision[k]),
                        (f'{k}-Recall', recall[k]),
                        (f'{k}-F-score', f_score[k]),
                ]
            }
            }
        ]),
        ignore_index=True)

        results.to_csv(RESULTS / "target_predictions" / "target_predictions.csv", index=False)

def run_shap_for_drug(drug, targets, genes) -> np.array:
    """
    For a given drug and pretrained model, calculate the SHAP values.
    Counts how many times the target gene(s) appears in top-k

    drug: the drug to test
    targets: the drug targets
    genes: the gene panel to check top-k features against
    """

    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    df = get_drug_rows(drug, responses, folds)

    total_hits = np.array([])
    for fold in sorted(df["fold"].unique()):
        X_outer_tr, y_outer_tr, X_te, y_te = prepare_fold(drug, fold, expr, responses, folds)
        X_outer_tr = X_outer_tr.to(device)
        y_outer_tr = y_outer_tr.to(device)
        X_te = X_te.to(device)
        y_te = y_te.to(device)

        model, _, _ = load_checkpoint(MODEL_DIR / f"{drug}_fold{fold}.pt")
        X_train, X_test, _, _ = standardize(X_outer_tr, X_te)

        gene_explainer = GeneGradientExplainer(model, X_train)

        hits_array = np.array([])
        for row in X_test:
            # Get all top k, then narrow down to 25, 50, 100
            top_genes = gene_explainer.get_top_k(row, max(K_VALUES))
            for k in K_VALUES:
                hits = 0
                top_k_genes = top_genes[:k]
                for top_gene in top_k_genes:
                    if genes[top_gene] in targets:
                        hits += 1
                hits_array = np.append(hits_array, hits)
        total_hits = total_hits + hits_array

    return total_hits

if __name__ == "__main__":
    run_shap()



