import pandas as pd
from pathlib import Path
import sys

from config import DATA
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize
from gnn.run_gnn import FOLDS_FILE, MODEL_DIR

from .gene_shap_explainer import GeneShapExplainer
from .gene_gradient_explainer import GeneGradientExplainer

def run_shap_on_gnn(drug):
    """
    Run SHAP on the GNN for a given drug. Ouputs top-k genes for each cell line
    """
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    df = get_drug_rows(drug, responses, folds)

    for fold in sorted(df["fold"].unique()):
        # Get the test data for this fold. Train data is used as background
        X_outer_tr, y_outer_tr, X_te, y_te = prepare_fold(drug, fold, expr, responses, folds)
        pretrained_model, _, _ = load_checkpoint(MODEL_DIR / f"{drug}_fold{fold}.pt")

        X_train, X_test, _, _ = standardize(X_outer_tr, X_te)

        gene_explainer = GeneGradientExplainer(pretrained_model, X_train)
        for row in X_test:
            top_k_genes = gene_explainer.get_top_k(row, 100)

if __name__ == "__main__":
    drugs = pd.read_csv(DATA / "drugs" / "drug_list_preliminary_controls.csv")["drug"].to_list()
    run_shap_on_gnn(drugs[0])



