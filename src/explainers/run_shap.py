import pandas as pd
import numpy as np
import os
import torch
from pathlib import Path
import time

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize, get_drug_targets, get_all_training_data
from gnn.run_gnn import FOLDS_FILE, MODEL_DIR
from gnn.metrics import precision_recall_f

from .gene_gradient_explainer import GeneGradientExplainer

K_VALUES = [10,25,50]
MODEL_TYPE = None

def run_shap(model_directory: Path=MODEL_DIR):
    """
    For each drug-model pair with targets, calculate the average number of putative target hits across
    all cell lines as well as mean precision, recall, and f-score
    """
    # Get the list of genes
    expr = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", index_col=0)
    genes = expr.columns.to_list()
    genes = [gene.split()[0].strip() for gene in genes]

    # Get the drug targets
    drug_targets_df = get_drug_targets()

    cols = [
        'Drug_ID',
        'Num_Targets',
        'Num_Cell_Lines',
        *(f"Mean_Top_{k}_Hits" for k in K_VALUES),
        *(metric for k in K_VALUES for metric in (f'Mean_Precision@{k}', f'Mean_Recall@{k}', f'Mean_F_score@{k}'))
    ]
    results = pd.DataFrame(columns=cols)
    entries = []
    for drug_row in drug_targets_df.itertuples():
        drug_id = drug_row.DRUG_ID

        # For this drug, get the targets
        drug_targets = drug_row.MAPPED_TARGET.split(",")

        # Get the SHAP rankings
        all_ranking_hits, rankings = run_shap_for_drug(model_directory, drug_id, drug_targets, genes)

        if all_ranking_hits is not None:
            # Calculate hits and metrics
            all_hits = [
                [sum(genes[gene_idx] in drug_targets for gene_idx in row[:k])for k in K_VALUES] for row in all_ranking_hits]

            all_scores = [
                [
                    precision_recall_f(
                        num_hits, k - num_hits, len(drug_targets) - num_hits
                    )
                    for k, num_hits in zip(K_VALUES, hits)
                ]
                for hits in all_hits
            ]

            mean_hits = np.mean(all_hits, axis=0)
            mean_precision = np.mean([[score[0] for score in scores] for scores in all_scores], axis=0)
            mean_recall = np.mean([[score[1] for score in scores] for scores in all_scores], axis=0)
            mean_f_score = np.mean([[score[2] for score in scores] for scores in all_scores], axis=0)

            entries.append(
                {
                    'Drug_ID': drug_id,
                    'Num_Cell_Lines': len(all_hits),
                    'Num_Targets': len(drug_targets),
                    **{
                        f'Mean_Top_{k}_Hits': mean_hits[index]
                        for index, k in enumerate(K_VALUES)
                    },
                    **{
                        metric_name: metric_val
                        for index, k in enumerate(K_VALUES)
                        for metric_name, metric_val in [
                            (f'Mean_Precision@{k}', mean_precision[index]),
                            (f'Mean_Recall@{k}', mean_recall[index]),
                            (f'Mean_F_score@{k}', mean_f_score[index]),
                        ]
                    },
                }
            )

            folder_path = RESULTS / f"{MODEL_TYPE}_target_predictions"
            os.makedirs(folder_path, exist_ok=True)

            # Save individual cell line rankings
            np.save(folder_path / f"{drug_id}_rankings.npy", rankings)

            # Save aggregated results
            results = pd.concat([results, pd.DataFrame([entries[-1]])],ignore_index=True)
            results.to_csv(folder_path / "target_predictions.csv", index=False)

def run_shap_for_drug(model_directory, drug, targets, genes) -> np.array:
    """
    For a given drug and pretrained model, calculate the SHAP values.
    Counts how many times the target gene(s) appears in top-k.

    drug: the drug to test
    targets: the drug targets
    genes: the gene panel to check top-k features against

    returns: an (n,K) matrix where n is the number of samples and K is the
    the number of values that k takes on.
    """

    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    expr, responses, _ = load_tables(DATA, FOLDS_FILE)
    X, y = get_all_training_data(drug, expr, responses)
    X = X.to(device)
    y = y.to(device)

    try:
        # See if a model exists
        model, _, _, _ = load_checkpoint(model_directory / f"{drug}_all_data.pt")
        model = model.to(device)
    except Exception as e:
        return None, None

    global MODEL_TYPE
    MODEL_TYPE = type(model).__name__

    # We only need the standardized X
    X, _, _, _ = standardize(X, X)
    gene_explainer = GeneGradientExplainer(model, X)

    # Get the rankings for our entire dataset
    rankings = gene_explainer.get_top_k(X, len(genes))
    all_hits = []
    for row in rankings:
        # Get all top k, then narrow down to 10,25,50
        hits_array = []
        for k in K_VALUES:
            hits = 0
            top_k_genes = row[:k]
            for top_gene in top_k_genes:
                if genes[top_gene] in targets:
                    hits += 1
            hits_array.append(hits)
        all_hits.append(hits_array)

    return np.array(all_hits), rankings

if __name__ == "__main__":
    start = time.perf_counter()
    run_shap()
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")



