import pandas as pd
import numpy as np
import torch
import os
from pathlib import Path

from config import DATA, RESULTS
from gnn.checkpoint import load_checkpoint
from gnn.data import prepare_fold, load_tables, get_drug_rows, prepare_fold, standardize, get_drug_targets
from gnn.run_gnn import FOLDS_FILE, MODEL_DIR
from gnn.train import fit
from gnn.metrics import precision_recall_f

from .gene_gradient_explainer import GeneGradientExplainer
from .run_shap import K_VALUES

MODEL_TYPE = None

def reset_weights(m):
    if hasattr(m, 'reset_parameters'):
        m.reset_parameters()

def run_shap_on_shuffled_data(model_directory: Path=MODEL_DIR):

    # Get the list of genes
    expr = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", index_col=0)
    genes = expr.columns.to_list()
    genes = [gene.split()[0].strip() for gene in genes]

    # Get the drug targets
    num_shuffles = 1
    drug_targets_df = get_drug_targets()
    cols = [
        'Drug_ID',
        'Num_Cell_Lines',
        'Num_targets',
        *(f"Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles" for k in K_VALUES),
        *(metric for k in K_VALUES for metric in (f'Mean_Precision@{k}_Across_{num_shuffles}_Shuffles',
                                                  f'Mean_Recall@{k}_Across_{num_shuffles}_Shuffles',
                                                  f'Mean_F_score@{k}_Across_{num_shuffles}_Shuffles'))
        ]
    results = pd.DataFrame(columns=cols)

    entries = []
    for drug_row in drug_targets_df.itertuples():
        drug_id = drug_row.DRUG_ID

        # For this drug, get the targets
        drug_targets = drug_row.MAPPED_TARGET.split(",")

        # Get the total number of SHAP hits for top-k features for k = 25,50,100
        all_hits = shap_shuffle_test(model_directory, drug_id, drug_targets, genes, num_shuffles)
        # Shape: (num_shuffles, num_cell_lines, num_k_values)
        if all_hits is not None:

            all_scores = [[[precision_recall_f(num_hits,k - num_hits, len(drug_targets) - num_hits) for k, num_hits in zip(K_VALUES, hits)] for hits in shuffle] for shuffle in all_hits]

            """Average over shuffles, then cell lines. I do this because F-score is nonlinear. That is,
            taking the F-score on the overall average number of hits across shuffles is not the same as
            taking the average F-score across all shuffles
            """
            mean_hits = np.mean(all_hits, axis=(0, 1))
            mean_precision = np.mean([[[s[0] for s in scores] for scores in shuffle] for shuffle in all_scores],axis=(0, 1))
            mean_recall = np.mean([[[s[1] for s in scores] for scores in shuffle] for shuffle in all_scores],axis=(0, 1))
            mean_f_score = np.mean([[[s[2] for s in scores] for scores in shuffle] for shuffle in all_scores],axis=(0, 1))

            entries.append(
                {
                    'Drug_ID': drug_id,
                    'Num_Cell_Lines': len(all_hits),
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
            results = pd.concat([results, pd.DataFrame([entries[-1]])],ignore_index=True)
            folder_path = RESULTS / f"{MODEL_TYPE}_target_predictions"
            os.makedirs(folder_path, exist_ok=True)
            results.to_csv(folder_path / "shuffled_target_predictions.csv",index=False)

def shap_shuffle_test(model_directory, drug, targets, genes, n_trials) -> np.array:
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
    found_model = False
    device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    df = get_drug_rows(drug, responses, folds)

    res = []

    for i in range(n_trials):
        df['ln_ic50'] = df['ln_ic50'].sample(frac=1, random_state=i).reset_index(drop=True)

        shuffle_results = []

        for fold in sorted(df["fold"].unique()):
            X_outer_tr, y_outer_tr, X_te, y_te = prepare_fold(drug, fold, expr, responses, folds)
            X_outer_tr = X_outer_tr.to(device)
            y_outer_tr = y_outer_tr.to(device)
            X_te = X_te.to(device)
            y_te = y_te.to(device)

            try:
                model, fit_params, ckpt = load_checkpoint(model_directory / f"{drug}_fold{fold}.pt")
                model = model.to(device)
            except Exception as e:
                continue

            global MODEL_TYPE
            MODEL_TYPE = type(model).__name__
            found_model = True

            # Reset the weights only
            model.apply(reset_weights)
            X_train, X_test, _, _ = standardize(X_outer_tr, X_te)
            # Retrain the model
            retrained_model, _ = fit(model, X_tr=X_train, y_tr=y_outer_tr, **fit_params)
            gene_explainer = GeneGradientExplainer(retrained_model, X_train)
            rankings = gene_explainer.get_top_k(X_test, max(K_VALUES))

            for row in rankings:
                hits_array = []

                for k in K_VALUES:
                    hits = 0
                    top_k_genes = row[:k]

                    for top_gene in top_k_genes:
                        if genes[top_gene] in targets:
                            hits += 1

                    hits_array.append(hits)

                shuffle_results.append(hits_array)

        res.append(np.array(shuffle_results))

    if found_model:
        res = np.stack(res, axis=0)
        return res

    return None

def calculate_enrichment(results_directory):

    real_shap_df = pd.read_csv(results_directory / "target_predictions.csv")
    shuffled_shap_df = pd.read_csv(results_directory / "shuffled_target_predictions.csv")

    # Assumes real and shuffled have the same shape and ordering
    assert len(real_shap_df) == len(shuffled_shap_df)
    assert real_shap_df['Drug_ID'].equals(shuffled_shap_df['Drug_ID'])

    entries = []
    for (_, real), (_, shuffled) in zip(real_shap_df.iterrows(),shuffled_shap_df.iterrows()):
        num_shuffles = shuffled['Num_Shuffles']
        entries.append(
            {
                'Drug_ID': real['Drug_ID'],
                'Num_targets': real['Num_Targets'],
                'Num_shuffles': num_shuffles,
                **{
                    f'Mean_Top_{k}_hits': real[f'Top_{k}_hits']
                    for k in K_VALUES
                },
                **{
                    f'Mean_Top_{k}_hits_Across_{num_shuffles}_shuffles': shuffled[f'Mean_Top_{k}_hits_Across_{num_shuffles}_shuffles']
                    for k in K_VALUES
                },
                **{
                    f'Enrichment@{k}': (
                        real[f'Top_{k}_hits'] / shuffled[f'Mean_Top_{k}_hits_Across_{num_shuffles}_shuffles']
                        if shuffled[f'Mean_Top_{k}_hits_Across_{num_shuffles}_shuffles'] != 0 else float('inf')
                    )
                    for k in K_VALUES
                },
            }
        )

    results = pd.DataFrame(entries)
    results.to_csv(results_directory / "enrichment_values.csv",index=False)


if __name__ == "__main__":
    run_shap_on_shuffled_data()


