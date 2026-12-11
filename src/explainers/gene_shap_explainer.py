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

        self.device = ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.to(self.device)
        # Background will be np array and accepts np array
        np.random.seed(42)
        background = shap.kmeans(X_train.detach().cpu().numpy(), clusters)
        self.explainer = shap.KernelExplainer(self.predict_output, background)


    def predict_output(self, X: np.array):
        """
        Wrapper function for Kernel Explainer to generate an output given np array
        of gene values
        """
        batch_size = 256
        outputs = []

        self.model.eval()

        with torch.inference_mode():

            for i in range(0, len(X), batch_size):
                gene_tensor = torch.tensor(
                    X[i:i + batch_size],
                    dtype=torch.float32,
                    device=self.device
                )

                with torch.no_grad():
                    out = self.model(gene_tensor).squeeze(-1)

                outputs.append(out.cpu().numpy().reshape(-1))

        return np.concatenate(outputs)

    def get_shap_values(self, X_test: torch.Tensor):
        """
        predicts SHAP values for a given input. Returns a np matrix S with
        size (len(x_text), len(feautures)) where S_i,j is the estimated effect
        that gene j of sample i had on the predicted value.
        """
        X_test_np = X_test.detach().cpu().numpy()
        shap_values = self.explainer.shap_values(X_test_np, n_sample=50)
        return shap_values

    def get_top_k(self, X_test: torch.Tensor, k):
        """
        Gets the top-k genes for ln_ic50 predictions, are based on absolute value.
        Takes the mean absolute Shapley value of each gene before ranking.

        returns: The indeces of the largest shap values for each sample.
        """

        assert X_test.shape[1] >= k, "Invalid input, k must be at most the number of genes."

        shap_values = np.squeeze(self.get_shap_values(X_test.to(self.device)), axis=-1)
        abs_shap_values = np.abs(shap_values)

        indices = np.argsort(abs_shap_values, axis=1)[:, -k:][:, ::-1]

        return indices


