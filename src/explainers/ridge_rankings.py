"""Ridge (linear regression) rankings per fold, plus their shuffle null.
Genes are ranked by |coefficient| (according to assignment doc); MinMax scaling puts all genes on the same
0-1 scale, so coefficient sizes are comparable across genes.
"""
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import MinMaxScaler

from config import DATA, FOLDS_FILE
from gnn.data import load_tables, get_drug_rows, split_fold
from explainers.ranking_utils import load_setup, best_ranks, RANKINGS, NULL_RANKS, N_FOLDS

ALPHAS = np.logspace(-2, 2, 5)
N_SHUFFLES = 1000
SEED = 0


def main():
    genes, drugs, _, drug_genes = load_setup()
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    (RANKINGS / "ridge").mkdir(parents=True, exist_ok=True)
    (NULL_RANKS / "ridge").mkdir(parents=True, exist_ok=True)

    shuffle_fold = np.arange(N_SHUFFLES) % N_FOLDS
    start = time.time()

    for n_done, drug in enumerate(drugs, 1):
        df = get_drug_rows(drug, responses, folds)
        rng = np.random.default_rng([SEED, drug])

        coef = np.zeros((N_FOLDS, len(genes)))
        alpha = np.zeros(N_FOLDS)
        test_rho = np.zeros(N_FOLDS)
        exact = np.zeros((N_SHUFFLES, 1))
        related = np.zeros((N_SHUFFLES, 1))

        for f in range(N_FOLDS):
            X_tr, y_tr, X_te, y_te = split_fold(df, expr, f)

            # scale with training cells only, then fit ridge
            # RidgeCV picks alpha by leave-one-out on training cells
            scaler = MinMaxScaler().fit(X_tr)
            Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)
            model = RidgeCV(alphas=ALPHAS).fit(Xs_tr, y_tr)
            coef[f] = model.coef_
            alpha[f] = model.alpha_
            test_rho[f] = spearmanr(y_te, model.predict(Xs_te))[0]

            # null: each column of Y is the training responses in a different random order
            shuffles = np.where(shuffle_fold == f)[0]
            Y = np.column_stack([rng.permutation(y_tr) for _ in shuffles])
            null_model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Xs_tr, Y)
            e, r = best_ranks(null_model.coef_, genes, drug_genes, drug)
            exact[shuffles, 0], related[shuffles, 0] = e, r

        np.savez(RANKINGS / "ridge" / f"{drug}.npz", scores=coef, alpha=alpha,
                 test_spearman=test_rho, genes=np.array(genes))
        np.savez(NULL_RANKS / "ridge" / f"{drug}.npz", exact=exact, related=related,
                 folds=shuffle_fold, n_shuffles=N_SHUFFLES)
        if n_done % 20 == 0 or n_done == len(drugs):
            print(f"{n_done}/{len(drugs)} drugs, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
