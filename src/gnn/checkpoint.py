import torch

from .model import GeneGCN

# Save configuration of model
# model_config = GeneGCN constructor settings (emb, hidden, ...), not the learned weights (those are in state_dict)
def save_checkpoint(path, model, model_config, fit_params, epochs, genes, mu, sd, drug, fold, seed):
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": model_config,
        "fit_params": fit_params,
        "epochs": epochs,
        "genes": genes,
        "mu": torch.tensor(mu, dtype=torch.float32),
        "sd": torch.tensor(sd, dtype=torch.float32),
        "drug": drug,
        "fold": int(fold),
        "seed": seed,
    }, path)

# Older checkpoints stored the constructor settings under "config" or "model_params"
def get_model_config(ckpt):
    for key in ("model_config", "model_params", "config"):
        if key in ckpt:
            return ckpt[key]
    raise KeyError("checkpoint has no model_config")

# Rebuild the model from loaded configuration (checkpoint)
def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd_ = ckpt["state_dict"]
    config = dict(get_model_config(ckpt))
    # checkpoints saved before edge_weight_threshold existed: keep every saved edge, don't re-filter at the default
    config.setdefault("edge_weight_threshold", 0.0)
    model = GeneGCN(sd_["edge_index"], sd_["edge_weight"],
                    n_genes=len(ckpt["genes"]), **config)
    fit_params = ckpt.get("fit_params")
    epochs = ckpt["epochs"]
    model.load_state_dict(sd_)
    model.eval()
    return model, fit_params, int(epochs), ckpt

if __name__ == "__main__":
    import numpy as np
    from data import load_tables, prepare_fold
    from train import predict
    expr, responses, folds = load_tables("data/fake")
    (_, _, _, _, X_te, _), mu, sd = prepare_fold("drugB", 0, expr, responses, folds)
    model, _, ckpt = load_checkpoint("results/models/gnn/drugB_fold0.pt")
    print("drug/fold:", ckpt["drug"], ckpt["fold"], " config:", get_model_config(ckpt))
    print("mu matches:", np.allclose(ckpt["mu"].numpy(), mu))
    print("first 3 predictions:", predict(model, X_te)[:3])
