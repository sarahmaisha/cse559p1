import pandas as pd
import numpy as np
import os
import torch
import multiprocessing as mp
import json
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

K_VALUES = [10,25,50,100,200]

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
        *(f"Top_{k}_Hits" for k in K_VALUES),S
        *(metric for k in K_VALUES for metric in (f'Precision@{k}', f'Recall@{k}', f'F_score@{k}'))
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
    rankings = []
    for worker_entries, worker_rankings in results:
        entries.extend(worker_entries)
        rankings.extend(worker_rankings)

    folder_path = TARGET_PREDICTIONS / target_results_subdirectory
    os.makedirs(folder_path, exist_ok=True)

    pd.DataFrame(entries).to_csv(folder_path / "target_predictions.csv",index=False)
    with open(folder_path / "target_rankings.json", "w") as f:
        json.dump(rankings, f, indent=4)

    print("Saved SHAP statistics and rankings to ", folder_path)

def drug_worker(gpu_id, drugs, model_directory, genes):
    """ Multiprocess drug worker for processing multiple drugs at once
    """
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    entries = []
    rankings = []

    for drug_id, mapped_targets in drugs:
        drug_targets = [t.split()[0].strip() for t in mapped_targets.split(",") if t.strip()]
        hits, ranking, num_cell_lines = run_shap_for_drug(model_directory, device, drug_id, drug_targets, genes)
        scores = [precision_recall_f(num_hits, k - num_hits, len(drug_targets) - num_hits) for k, num_hits in zip(K_VALUES, hits)]

        precision = [score[0] for score in scores]
        recall = [score[1] for score in scores]
        f_score = [score[2] for score in scores]

        entries.append(
            {
                'Drug_ID': drug_id,
                'Num_Cell_Lines': num_cell_lines,
                'Num_Targets': len(drug_targets),
                **{
                    f'Top_{k}_Hits': hits[index]
                    for index, k in enumerate(K_VALUES)
                },
                **{
                    metric_name: metric_val
                    for index, k in enumerate(K_VALUES)
                    for metric_name, metric_val in [
                        (f'Precision@{k}', precision[index]),
                        (f'Recall@{k}', recall[index]),
                        (f'F_score@{k}', f_score[index]),
                    ]
                },
            }
        )

        rankings.append({drug_id: ranking})
    return entries, rankings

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
    ranking = gene_explainer.get_ranking(X)
    target_set = set(targets)

    ranked_genes = [genes[idx] for idx in ranking]
    hits_array = [sum(gene in target_set for gene in ranked_genes[:k]) for k in K_VALUES]

    return np.array(hits_array), ranked_genes, len(X)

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



