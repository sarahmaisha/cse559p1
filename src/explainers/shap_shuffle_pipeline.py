import pandas as pd
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize, get_drug_targets
from gnn.run_gnn import FOLDS_FILE, MODEL_DIR
from gnn.train import fit

from .gene_gradient_explainer import GeneGradientExplainer
from .run_shap_gnn import K_VALUES

def reset_weights(m):
    if hasattr(m, 'reset_parameters'):
        m.reset_parameters()

def performed_shap_on_shuffled_data():

    # Get the list of genes
    expr = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", index_col=0)
    genes = expr.columns.to_list()
    genes = [gene.split()[0].strip() for gene in genes]

    # Get the drug targets
    drug_targets_df = get_drug_targets()

    results = pd.DataFrame(columns=['Drug_ID'] + ["Shuffles"] + [f"Top-{k}-hits" for k in K_VALUES])
    num_shuffles = 1000


    for drug_row in drug_targets_df.itertuples():
        drug_id = drug_row.DRUG_ID

        # For this drug, get the targets
        drug_targets = drug_row.MAPPED_TARGET.split(",")

        # Get the total number of SHAP hits for top-k features for k = 25,50,100
        total_hits = shap_shuffle_test(drug_id, drug_targets, genes, num_shuffles)
        results = pd.concat(results,pd.DataFrame([
            {
                "Drug_ID": drug_id,
                "Shuffles":num_shuffles,
                f"Top-{K_VALUES[0]}-hits": total_hits[0],
                f"Top-{K_VALUES[1]}-hits": total_hits[1],
                f"Top-{K_VALUES[2]}-hits": total_hits[2],
            }
        ]), ignore_index=True)
        results.to_csv(RESULTS / "shuffled_target_predictions" / "shuffled_target_predictions.csv", index=False)


def shap_shuffle_test(drug, targets, genes, n_trials) -> np.array:
    """
    For a given drug, retrain a model (with fixed hyperparams) on shuffled ln_IC50 responses and
    recalculate shap values. Counts how many times the target gene(s) appears in top-k

    drug: the drug to test
    targets: drug target genes
    genes: gene panel to compare top-k features against
    n_trials: the number of shuffles + retrains to perform
    """

    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    df = get_drug_rows(drug, responses, folds)

    total_hits = np.array([])
    for i in range(n_trials):

        # Shuffle the responses column
        df['ln_ic50'] = df['ln_ic50'].sample(frac=1, random_state=i).reset_index(drop=True)

        for fold in sorted(df["fold"].unique()):
            X_outer_tr, y_outer_tr, X_te, y_te = prepare_fold(drug, fold, expr, responses, folds)
            X_outer_tr = X_outer_tr.to(device)
            y_outer_tr = y_outer_tr.to(device)
            X_te = X_te.to(device)
            y_te = y_te.to(device)

            model, fit_params, ckpt = load_checkpoint(MODEL_DIR / f"{drug}_fold{fold}.pt")
            # Reset the weights only
            model.apply(reset_weights)

            X_train, X_test, _, _ = standardize(X_outer_tr, X_te)

            # Retrain the model
            retrained_model, _ = fit(model, X_tr=X_train, y_tr=y_outer_tr, **fit_params)

            gene_explainer = GeneGradientExplainer(retrained_model, X_train)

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
    performed_shap_on_shuffled_data()
