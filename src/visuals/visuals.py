import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import pandas as pd
import seaborn as sns
import numpy as np

def plotPredVsTrue(y_true, y_pred, drug_name):

    s_coeff = spearmanr(y_true, y_pred).statistic
    # Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_true, y_pred, alpha=0.75, color='steelblue', edgecolors='k',label=f'Spearman ρ = {s_coeff:.2f}')
    ax.legend()
    ax.set_title(f"True v.s. Predicted LN_IC50 values for {drug_name}")
    ax.set_xlabel("True Value")
    ax.set_ylabel("Predicted Value")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

def plot_absolute_error_density(*true_pred_pairs, labels=None):
    sns.set_theme()

    n = len(true_pred_pairs)
    fig, axes = plt.subplots(nrows=n,ncols=1,figsize=(8, 2.0 * n),sharex=True)

    if n == 1:
        axes = [axes]

    if labels is None:
        labels = [f"Model {i + 1}" for i in range(n)]

    for ax, (y_true, y_pred), label in zip(axes, true_pred_pairs, labels):
        absolute = (y_true - y_pred).abs().to_frame(name="Absolute Error")
        mean = np.mean(np.array(absolute))
        std = np.std(np.array(absolute))

        sns.kdeplot(data=absolute, x="Absolute Error", fill=True, ax=ax, label=f'μ = {mean:.2f}\n\nσ = {std:.2f}')

        ax.legend(handlelength=1)
        ax.set_ylim(0, 0.8)
        ax.set_xlim(-1.0,6.0)

        ax.set_ylabel(label)
        ax.set_xlabel(None)

    axes[-1].set_xlabel("Absolute Error")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    gnn_preds = pd.read_csv("gnn_predictions.csv")
    mlp_preds = pd.read_csv("mlp_predictions.csv")
    ridge_preds = pd.read_csv("baseline_ridge_predictions.csv")
    dummy_preds =pd.read_csv("baseline_dummy_predictions.csv")


    gnn_y_pred = gnn_preds["y_pred"]
    gnn_y_true = gnn_preds["y_true"]

    mlp_y_pred = mlp_preds["y_pred"]
    mlp_y_true = mlp_preds["y_true"]

    ridge_y_pred = ridge_preds["y_pred"]
    ridge_y_true = ridge_preds["y_true"]

    dummy_y_pred = dummy_preds["y_pred"]
    dummy_y_true = dummy_preds["y_true"]
    print(gnn_y_true.size)

    plot_absolute_error_density(
        (gnn_y_pred, gnn_y_true),
        (mlp_y_pred, mlp_y_true),
        (ridge_y_pred, ridge_y_true),
        (dummy_y_pred, dummy_y_true),
        labels=["GCN", "MLP", "Ridge Regression", "Direct Measurment"]
    )

