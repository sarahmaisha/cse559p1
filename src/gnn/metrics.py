import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import root_mean_squared_error, r2_score

# RMSE is the primary metric (error in LN_IC50 units); Spearman is a secondary, rank-based check.
def all_metrics(y_true, y_pred):
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }

def precision_recall_f(true_positve, false_positve, false_negative):
    """Given TP, FP, FN, returns precision score, recall score, and F-score in that order
    """

    precision = float(true_positve) / (true_positve + false_positve) if (true_positve + false_positve) > 0 else 0.0
    recall = float(true_positve) / (true_positve + false_negative) if (true_positve + false_negative) > 0 else 0.0
    f_score = 2 * (precision * recall) / (precision+recall) if (precision+recall) > 0 else 0.0

    return precision, recall, f_score

def f_beta_score(true_positve, false_positve, false_negative, beta):
    """ Returns F_Beta-score given TP, FP, FN, and Beta
    """
    precision = float(true_positve) / (true_positve + false_positve) if (true_positve + false_positve) > 0 else 0.0
    recall = float(true_positve) / (true_positve + false_negative) if (true_positve + false_negative) > 0 else 0.0
    return (1 + beta**2) * ((precision*recall) / ((beta**2 *precision) + recall))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y_true = rng.normal(3, 1.5, 100)
    print("good model: ", all_metrics(y_true, y_true + rng.normal(0, 0.5, 100)))
    print("predict mean:", all_metrics(y_true, np.full(100, y_true.mean()) + rng.normal(0, 1e-9, 100)))
