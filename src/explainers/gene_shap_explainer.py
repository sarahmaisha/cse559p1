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
        self.model = model.to("cuda")
        self.model.eval()
        # Background will be np array and accepts np array
        background = shap.kmeans(X_train.detach().cpu().numpy(), clusters)
        self.explainer = shap.KernelExplainer(self.predict_output, background)


    def predict_output(self, X: np.array):
        """
        Wrapper function for Kernel Explainer to generate an output given np array
        of gene values
        """
        batch_size = 32
        outputs = []

        for i in range(0, len(X), batch_size):
            gene_tensor = torch.tensor(
                X[i:i + batch_size],
                dtype=torch.float32,
                device="cuda"
            )

            with torch.no_grad():
                out = self.model(gene_tensor).squeeze(-1)

            outputs.append(out.cpu().numpy())

        return np.concatenate(outputs)

    def get_shap_values(self, X_test: torch.Tensor):
        """
        predicts SHAP values for a given input. Returns a np matrix S with
        size (len(x_text), len(feautures)) where S_i,j is the estimated effect
        that gene j of sample i had on the predicted value.
        """
        X_test_np = X_test.detach().cpu().numpy()
        shap_values = self.explainer.shap_values(X_test_np, n_samples=100)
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


