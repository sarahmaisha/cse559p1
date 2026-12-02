import numpy as np
import shap
import torch
import torch.nn as nn


class GeneShapExplainer:
    """
    Class for predicting gene importance. Uses a wrapped version of a torch nn.Module to get predictions
    and estimate gene importance in predicting ln_IC50a
    """

    def __init__(self, model: nn.Module, X_train: torch.Tensor, clusters: int):
        """"""
        self.model = model
        # Background will be np array and accepts np array
        background = shap.kmeans(X_train.detach().cpu().numpy(), clusters)
        self.explainer = shap.KernelExplainer(self.predict_output, background)


    def predict_output(self, gene_values: np.array):
        """
        Wrapper function for Kernel Explainer to generate an output given np array
        of gene values
        """

        # gene_values has shape n_samples x num_gene_features

        self.model.eval()
        with torch.no_grad():
            gene_tensor = torch.tensor(gene_values, dtype=torch.float32)
            out = self.model(gene_tensor).squeeze(-1)

        # Must return a numpy array
        return out.cpu().numpy()

    def get_shap_values(self, X_test: torch.Tensor):
        """
        predicts SHAP values for a given input. Returns a np matrix S with
        size (len(x_text), len(feautures)) where S_i,j is the estimated effect
        that gene j of sample i had on the predicted value.
        """
        X_test_np = X_test.detach().cpu().numpy()
        shap_values = self.explainer.shap_values(X_test_np)
        return shap_values

    def get_top_k(self, X_test: torch.Tensor, k):
        """
        Gets the top-k genes for ln_ic50 predictions, rankings are based on which
        genes are guessed to have driven the prediction down the most. If multiple samples
        are given in X_test, takes the mean Shapley value of each gene before ranking.
        """

        assert X_test.shape[1] >= k, "Invalid input, k must be at most the number of genes."

        shap_values = self.get_shap_values(X_test)
        mean_shap_values = np.mean(shap_values, axis=0)
        mean_shap_values = np.sort(mean_shap_values)

        return mean_shap_values[:k+1]


