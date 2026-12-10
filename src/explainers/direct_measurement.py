import numpy as np
from config import DATA, RESULTS, FOLDS_FILE
from gnn.data import load_tables, get_drug_rows, split_fold

def direct_scores(X, y, frac):
    order = np.argsort(y)
    i = max(1, round(frac * len(y)))
    sensitive = X[order[:i]].mean(axis=0)
    resistant = X[order[-i:]].mean(axis=0)
    # one score per gene
    return sensitive - resistant

FRACS = np.round(np.arange(0.05, 0.51, 0.05), 2)
# keep for debugging
CONTROLS = [1909, 1017, 1558, 1507, 1054, 1593]

def main():
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    genes = [g.split()[0] for g in expr.columns]
    drugs = sorted(responses["drug"].unique())
    # drug loop
    for drug in drugs:
        df = get_drug_rows(drug, responses, folds)
        assert sorted(df["fold"].unique()) == [0, 1, 2, 3, 4], f"{drug}: unexpected folds"
        scores = np.zeros((5, len(FRACS), len(genes)))
        for f in sorted(df["fold"].unique()):
            X_tr, y_tr, _, _ = split_fold(df, expr, f)
            for t, frac in enumerate(FRACS):
                scores[f, t] = direct_scores(X_tr, y_tr, frac)

        out_dir = RESULTS / "rankings" / "direct"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / f"{drug}.npz", scores=scores, fracs=FRACS, genes=np.array(genes))

if __name__ == "__main__":
    main()


