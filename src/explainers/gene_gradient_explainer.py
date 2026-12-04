import numpy as np
import shap
import torch
import torch.nn as nn

class GeneGradientExplainer:
    """
    Class for predicting gene importance. Uses a wrapped version of a torch nn.Module to get predictions
    and estimate gene importance in predicting ln_IC50a
    """

    def __init__(self, model: nn.Module, X_train: torch.Tensor):
        self.device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.explainer = shap.GradientExplainer(self.model, X_train.to(self.device))

    def get_shap_values(self, X_test: torch.Tensor):
        """
        predicts SHAP values for a given input. Returns a np matrix S with
        size (len(x_text), len(feautures)) where S_i,j is the estimated effect
        that gene j of sample i had on the predicted value.
        """
        shap_values = self.explainer.shap_values(X_test)
        return shap_values

    def get_top_k(self, X_test: torch.Tensor, k):
        """
        Gets the top-k genes for ln_ic50 predictions, are based on absolute value. If multiple samples
        are given in X_test, takes the mean absolute Shapley value of each gene before ranking.
        """

        assert X_test.shape[-1] >= k, "Invalid input, k must be at most the number of genes."

        if X_test.dim() < 2:
            X_test = X_test.unsqueeze(0)

        shap_values = np.squeeze(self.get_shap_values(X_test.to(self.device)), axis=-1)
        mean_shap_values = np.mean(np.abs(shap_values), axis=0)

        indices = np.argpartition(mean_shap_values, -k)[-k:]

        return indices


