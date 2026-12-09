import pandas as pd
import numpy as np
import os
import torch
import multiprocessing as mp
from pathlib import Path
import time
import traceback

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize, get_drug_targets, get_all_training_data
from gnn.run_gnn import FOLDS_FILE, GNN_MODEL_DIRECTORY
from gnn.metrics import precision_recall_f

from .gene_gradient_explainer import GeneGradientExplainer

TARGET_PREDICTIONS = RESULTS / "target_predictions"

K_VALUES = [10,25,50]

def run_shap(target_results_subdirectory, model_directory: Path=GNN_MODEL_DIRECTORY):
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

    drugs = [(int(row.DRUG_ID), row.MAPPED_TARGET)for row in drug_targets_df.itertuples()][:2]

    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} gpus available")

    # Split drugs to gpus evenly as possible
    drug_groups = [[] for _ in range(num_gpus)]
    for i, drug in enumerate(drugs):
        drug_groups[i % num_gpus].append(drug)

    ctx = mp.get_context("spawn")
    with ctx.Pool(num_gpus) as pool:
        try:
            results = pool.starmap(drug_worker, [(i, group, model_directory, genes) for i, group in enumerate(drug_groups)])
        except Exception:
            traceback.print_exc()
            raise

    entries = []
    for worker_entries in results:
        entries.extend(worker_entries)

    folder_path = TARGET_PREDICTIONS / target_results_subdirectory
    os.makedirs(folder_path, exist_ok=True)

    pd.DataFrame(entries).to_csv(folder_path / "target_predictions.csv",index=False)

def drug_worker(gpu_id, drugs, model_directory, genes):
    """ Multiprocess drug worker for processing multiple drugs at once
    """
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    entries = []

    for drug_id, mapped_targets in drugs:
        drug_targets = [t.split()[0].strip() for t in mapped_targets.split(",") if t.strip()]
        all_hits, rankings = run_shap_for_drug(model_directory, device, drug_id, drug_targets, genes)
        all_scores = [
            [
                precision_recall_f(num_hits, k - num_hits, len(drug_targets) - num_hits) for k, num_hits in zip(K_VALUES, hits)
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

    return entries

def run_shap_for_drug(model_directory, device, drug, targets, genes) -> np.array:
    """
    For a given drug and pretrained model, calculate the SHAP values.
    Counts how many times the target gene(s) appears in top-k.

    drug: the drug to test
    targets: the drug targets
    genes: the gene panel to check top-k features against

    returns: an (n,K) matrix where n is the number of samples and K is the
    the number of values that k takes on.
    """
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    X, y = get_all_training_data(drug, expr, responses, folds)
    X = X.to(device)
    y = y.to(device)

    # This requires that all models are present to work
    model, _, _, _ = load_checkpoint(model_directory / f"{drug}_all_data.pt")
    model = model.to(device)

    # We only need the standardized X
    X, _, _, _ = standardize(X, X)
    gene_explainer = GeneGradientExplainer(model, X)

    # Get the rankings for our entire dataset
    rankings = gene_explainer.get_top_k(X, len(genes))
    all_hits = []
    target_set = set(targets)
    for row in rankings:
        ranked_genes = [genes[idx] for idx in row]
        target_ranks = [i + 1 for i, gene in enumerate(ranked_genes)if gene in target_set]
        print("Target ranks:", target_ranks)
        hits_array = [sum(gene in target_set for gene in ranked_genes[:k])for k in K_VALUES]
        all_hits.append(hits_array)
    return np.array(all_hits), rankings

def check_all_models_exist(model_directory):
    """ Ensure all models for each drug are loadable
    """
    drug_targets_df = get_drug_targets()
    drugs = [(row.DRUG_ID, row.MAPPED_TARGET)for row in drug_targets_df.itertuples()]
    for drug in drugs:
        load_checkpoint(model_directory / f"{drug[0]}_all_data.pt")

if __name__ == "__main__":
    print("Checking all models exist...")
    check_all_models_exist(GNN_MODEL_DIRECTORY)
    print("Check complete. All models found")

    start = time.perf_counter()

    results_subdirectory = "gnn"
    run_shap(results_subdirectory)

    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")



