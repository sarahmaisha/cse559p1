import json
import pandas as pd
import numpy as np
from collections import defaultdict

from config import  DATA, SEED, FOLDS_FILE, RESULTS
from ..gnn.data import get_drug_targets, load_tables, get_all_training_data

"""
Contains some functions for analysing SHAP results
"""

def precision_recall_f(true_positve, false_positve, false_negative):
    """Given TP, FP, FN, returns precision score, recall score, and F-score in that order
    """

    precision = float(true_positve) / (true_positve + false_positve) if (true_positve + false_positve) > 0 else 0.0
    recall = float(true_positve) / (true_positve + false_negative) if (true_positve + false_negative) > 0 else 0.0
    f_score = 2 * (precision * recall) / (precision+recall) if (precision+recall) > 0 else 0.0

    return precision, recall, f_score

def top_k_analysis(rankings, k_values):

    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    rankings = json.load(f)
    drug_targets_df = get_drug_targets()
    drug_targets = dict((row.DRUG_ID, [t.split()[0].strip() for t in row.MAPPED_TARGET.split(",") if t.strip()]) for row in drug_targets_df.itertuples())
    hits = {}
    for drug_id, ranking in rankings.items():
        hits_array = [sum(gene in drug_targets[int(drug_id)] for gene in ranking[:k]) for k in k_values]
        hits[drug_id] = hits_array

    entries = []

    for drug_id, hits in hits.items():
        X, y = get_all_training_data(drug_id, expr, responses, folds)
        scores = [precision_recall_f(num_hits, k - num_hits, len(drug_targets[int(drug_id)]) - num_hits) for k, num_hits in zip(k_values, hits)]
        precision = [score[0] for score in scores]
        recall = [score[1] for score in scores]
        f_score = [score[2] for score in scores]

        entries.append(
            {
                'Drug_ID': drug_id,
                'Num_Cell_Lines': len(X),
                'Num_Targets': len(drug_targets[int(drug_id)]),
                **{
                    f'Top_{k}_Hits': hits[index]
                    for index, k in enumerate(k_values)
                },
                **{
                    metric_name: metric_val
                    for index, k in enumerate(k_values)
                    for metric_name, metric_val in [
                        (f'Precision@{k}', precision[index]),
                        (f'Recall@{k}', recall[index]),
                        (f'F_score@{k}', f_score[index]),
                    ]
                },
            }
        )

    pd.DataFrame(entries).to_csv("target_predictions.csv",index=False)

def top_k_analysis_closely_related_genes(rankings, interactions_scores, k_values, cutoff):
    score_dict = defaultdict(dict)

    for interaction in interactions_scores:
        score_dict[interaction[0].split()[0].strip()][interaction[1].split()[0].strip()] = interaction[2]
        score_dict[interaction[1].split()[0].strip()][interaction[0].split()[0].strip()] = interaction[2]

    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    drug_targets_df = get_drug_targets()
    drug_targets = dict((row.DRUG_ID, [t.split()[0].strip() for t in row.MAPPED_TARGET.split(",") if t.strip()]) for row in drug_targets_df.itertuples())

    for drug_id, targets in drug_targets.items():
        targets_copy = targets.copy()
        for target in targets_copy:
            relations = score_dict[target]
            for related_gene, score in relations.items():
                if score >= cutoff and related_gene not in targets:
                    drug_targets[drug_id].append(related_gene)

    hits = {}
    for drug_id, ranking in rankings.items():
        hits_array = [sum(gene in drug_targets[int(drug_id)] for gene in ranking[:k]) for k in k_values]
        hits[drug_id] = hits_array

    entries = []

    for drug_id, hits in hits.items():
        X, y = get_all_training_data(drug_id, expr, responses, folds)
        scores = [precision_recall_f(num_hits, k - num_hits, len(drug_targets[int(drug_id)]) - num_hits) for k, num_hits in zip(k_values, hits)]
        precision = [score[0] for score in scores]
        recall = [score[1] for score in scores]
        f_score = [score[2] for score in scores]

        entries.append(
            {
                'Drug_ID': drug_id,
                'Num_Cell_Lines': len(X),
                'Num_Targets': len(drug_targets[int(drug_id)]),
                **{
                    f'Top_{k}_Hits': hits[index]
                    for index, k in enumerate(k_values)
                },
                **{
                    metric_name: metric_val
                    for index, k in enumerate(k_values)
                    for metric_name, metric_val in [
                        (f'Precision@{k}', precision[index]),
                        (f'Recall@{k}', recall[index]),
                        (f'F_score@{k}', f_score[index]),
                    ]
                },
            }
        )

    pd.DataFrame(entries).to_csv("target_predictions_with_related_genes.csv",index=False)


def calculate_enrichment(results_directory, k_values):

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
                    for k in k_values
                },
                **{
                    f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles': shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles']
                    for k in k_values
                },
                **{
                    f'Enrichment@{k}': (
                        real[f'Mean_Top_{k}_Hits'] / shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles']
                        if shuffled[f'Mean_Top_{k}_Hits_Across_{num_shuffles}_Shuffles'] != 0 else (float('inf')
                                                                                                    if real[f'Mean_Top_{k}_Hits'] > 0 else 0.0)
                    )
                    for k in k_values
                },
            }
        )

    results = pd.DataFrame(entries)
    results.to_csv(results_directory / "enrichment_values.csv",index=False)


# Helper func
def make_one_dict(res_path):
    with open(res_path, "r") as f:
        l = json.load(f)

    r = {}
    for item in l:
        r.update(item)
    with open(res_path, "w") as f:
        json.dump(r, f, indent=4)


