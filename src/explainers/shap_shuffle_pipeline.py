import pandas as pd
import numpy as np
import torch
import time
import json
import multiprocessing as mp
import os
from pathlib import Path

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import load_tables, get_drug_rows, standardize, get_drug_targets, get_all_training_data
from gnn.run_gnn import FOLDS_FILE, GNN_MODEL_DIRECTORY
from gnn.train import fit
from gnn.metrics import precision_recall_f

from .gene_gradient_explainer import GeneGradientExplainer
from .run_shap import K_VALUES, TARGET_PREDICTIONS, check_all_models_exist


def reset_weights(m):
    if hasattr(m, 'reset_parameters'):
        m.reset_parameters()

def run_shap_on_shuffled_data(target_results_directory, model_directory: Path=GNN_MODEL_DIRECTORY):

    # Get the list of genes
    expr = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", index_col=0)
    genes = expr.columns.to_list()
    genes = [gene.split()[0].strip() for gene in genes]

    # Get the drug targets
    # 80 shuffles per drug (25 drugs x 80 shuffles)
    num_shuffles = 80
    drug_targets_df = get_drug_targets()
    cols = [
        'Drug_ID',
        'Num_Cell_Lines',
        'Num_Shuffles',
        'Num_Targets',
        *(f"Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles" for k in K_VALUES),
        *(metric for k in K_VALUES for metric in (f'Mean_Precision@{k}_Across_{num_shuffles}_Shuffles',
                                                  f'Mean_Recall@{k}_Across_{num_shuffles}_Shuffles',
                                                  f'Mean_F_score@{k}_Across_{num_shuffles}_Shuffles'))
        ]
    results = pd.DataFrame(columns=cols)

    # only the 25 drugs picked for the shuffle test
    shuffle_drugs = set(pd.read_csv(RESULTS / "analysis" / "shuffle_drugs.csv")["drug"])
    drugs = [(row.DRUG_ID, row.MAPPED_TARGET) for row in drug_targets_df.itertuples() if row.DRUG_ID in shuffle_drugs]
    print(f"Shuffle test on {len(drugs)} drugs x {num_shuffles} shuffles")

    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} gpus available")

    # Split drugs to gpus evenly as possible
    drug_groups = [[] for _ in range(num_gpus)]
    for i, drug in enumerate(drugs):
        drug_groups[i % num_gpus].append(drug)

    ctx = mp.get_context("spawn")
    with ctx.Pool(num_gpus) as pool:
        results = pool.starmap(drug_worker, [(i, group, model_directory, genes, num_shuffles) for i, group in enumerate(drug_groups)])

    entries = []
    rankings = {}
    for worker_entries, worker_rankings in results:
        entries.extend(worker_entries)
        rankings.update(worker_rankings)

    folder_path = TARGET_PREDICTIONS / target_results_directory
    os.makedirs(folder_path, exist_ok=True)
    pd.DataFrame(entries).to_csv(folder_path / "shuffled_target_predictions.csv",index=False)
    with open(folder_path / "shuffled_target_rankings.json", "w") as f:
        json.dump(rankings, f, indent=4)

    print("Saved Shuffled SHAP statistics and rankings to ", folder_path)

def drug_worker(gpu_id, drugs, model_directory, genes, num_shuffles):
    """ Multiprocess drug worker for processing multiple drugs at once
    """
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    entries = []
    rankings = {}
    for drug_id, mapped_targets in drugs:
        drug_targets = [t.split()[0].strip() for t in mapped_targets.split(",") if t.strip()]

        all_hits, ranking, num_cell_lines = shap_shuffle_test(model_directory, device, drug_id, drug_targets, genes, num_shuffles)

        all_scores = [[precision_recall_f(num_hits,k - num_hits, len(drug_targets) - num_hits) for k, num_hits in zip(K_VALUES, shuffle)] for shuffle in all_hits]

        """Average over shuffles. I do this because F-score is nonlinear. That is,
        taking the F-score on the overall average number of hits across shuffles is not the same as
        taking the average F-score across all shuffles
        """
        mean_hits = np.mean(all_hits, axis=0)
        mean_precision = np.mean([[s[0] for s in scores] for scores in all_scores],axis=0)
        mean_recall = np.mean([[s[1] for s in scores] for scores in all_scores],axis=0)
        mean_f_score = np.mean([[s[2] for s in scores] for scores in all_scores],axis=0)

        entries.append(
            {
                'Drug_ID': drug_id,
                'Num_Cell_Lines': num_cell_lines,
                'Num_Shuffles': num_shuffles,
                'Num_Targets': len(drug_targets),
                **{
                    f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles': mean_hits[index]
                    for index, k in enumerate(K_VALUES)
                },
                **{
                    metric_name: metric_val
                    for index, k in enumerate(K_VALUES)
                    for metric_name, metric_val in [
                        (f'Mean_Precision@{k}_Across_{num_shuffles}_Shuffles', mean_precision[index]),
                        (f'Mean_Recall@{k}_Across_{num_shuffles}_Shuffles', mean_recall[index]),
                        (f'Mean_F_score@{k}_Across_{num_shuffles}_Shuffles', mean_f_score[index]),
                    ]
                },
            }
        )

        rankings[drug_id] = ranking

    return entries, rankings

def shap_shuffle_test(model_directory, device, drug, targets, genes, n_trials) -> np.array:
    """
    For a given drug, retrain a model (with fixed hyperparams) on shuffled ln_IC50 responses and
    recalculate shap values. Counts how many times the target gene(s) appears in top-k

    drug: the drug to test
    targets: drug target genes
    genes: gene panel to compare top-k features against
    n_trials: the number of shuffles + retrains to perform

    returns: an array of length n_trials where each element is itself the the number of top-k hits for every cell line, for each k
    in K_VALUES. Thus the shape of the return value is (n_trials, n_samples, len(K_VALUES))
    """
    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    res = []
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    X, y = get_all_training_data(drug, expr, responses, folds)
    X = X.to(device)
    y = y.to(device)

    model, fit_params, epochs, _ = load_checkpoint(model_directory / f"{drug}_all_data.pt")
    model = model.to(device)

    # We only need the standardized X
    X, _, _, _ = standardize(X, X)
    y_original = y.clone()
    target_set = set(targets)
    # bug fix: one ranked gene list per shuffle (before, only the last shuffle's list was kept)
    all_rankings = []

    for i in range(n_trials):
        g = torch.Generator(device=y_original.device)
        g.manual_seed(i)
        idx = torch.randperm(y_original.size(0), generator=g, device=y_original.device)
        y = y_original[idx]


        # Reset the weights only
        model.apply(reset_weights)

        # Retrain the model
        retrained_model, _ = fit(model, X_tr=X, y_tr=y, max_epochs=epochs, **fit_params)
        gene_explainer = GeneGradientExplainer(retrained_model, X)
        ranking = gene_explainer.get_ranking(X)
        ranked_genes = [genes[idx] for idx in ranking]
        all_rankings.append(ranked_genes)
        hits_array = [sum(gene in target_set for gene in ranked_genes[:k]) for k in K_VALUES]
        res.append(hits_array)

    res = np.stack(res, axis=0)
    # all_rankings: list of n_trials gene lists
    return res, all_rankings, len(X)


def calculate_enrichment(results_directory):

    real_shap_df = pd.read_csv(results_directory / "target_predictions.csv")
    shuffled_shap_df = pd.read_csv(results_directory / "shuffled_target_predictions.csv")

    # Assumes real and shuffled have the same shape and ordering
    assert len(real_shap_df) == len(shuffled_shap_df)
    assert real_shap_df['Drug_ID'].equals(shuffled_shap_df['Drug_ID'])

    entries = []
    for (_, real), (_, shuffled) in zip(real_shap_df.iterrows(),shuffled_shap_df.iterrows()):
        num_shuffles = int(shuffled['Num_Shuffles'])
        entries.append(
            {
                'Drug_ID': real['Drug_ID'],
                'Num_Targets': real['Num_Targets'],
                'Num_shuffles': num_shuffles,
                **{
                    f'Mean_Top_{k}_Hits': real[f'Mean_Top_{k}_Hits']
                    for k in K_VALUES
                },
                **{
                    f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles': shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles']
                    for k in K_VALUES
                },
                **{
                    f'Enrichment@{k}': (
                        real[f'Mean_Top_{k}_Hits'] / shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles']
                        if shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles'] != 0 else (float('inf')
                                                                                                    if real[f'Mean_Top_{k}_Hits'] > 0 else 0.0)
                    )
                    for k in K_VALUES
                },
            }
        )

    results = pd.DataFrame(entries)
    results.to_csv(results_directory / "enrichment_values.csv",index=False)


if __name__ == "__main__":
    check_all_models_exist(GNN_MODEL_DIRECTORY)
    start = time.perf_counter()
    res_subdirectory = "gnn"
    run_shap_on_shuffled_data(TARGET_PREDICTIONS / res_subdirectory)
    end = time.perf_counter()
    print(f"Elapsed time: {end - start:.4f} seconds")
    #calculate_enrichment(TARGET_PREDICTIONS / "gnn")


