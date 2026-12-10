"""Shuffle null for direct measurement.

"""
import time

import numpy as np

from config import DATA, FOLDS_FILE
from gnn.data import load_tables, get_drug_rows, split_fold
from explainers.direct_measurement import FRACS, direct_scores
from explainers.ranking_utils import load_setup, best_ranks, NULL_RANKS, N_FOLDS

N_SHUFFLES = 1000
SEED = 0

# Same result as direct_scores() for every tail size, but sorts the cells only once.
def direct_scores_all_tails(X, y, fracs):
    n = len(y)
    order = np.argsort(y)
    # csum[j] = summed expression of the j+1 most sensitive cells
    csum = np.cumsum(X[order], axis=0)
    total = csum[-1]
    out = np.empty((len(fracs), X.shape[1]))
    for t, frac in enumerate(fracs):
        i = max(1, round(frac * n))
        # mean of the first i cells
        sensitive = csum[i - 1] / i
        # mean of the last i cells
        resistant = (total - csum[n - i - 1]) / i
        out[t] = sensitive - resistant
    return out


def main():
    genes, drugs, _, drug_genes = load_setup()
    expr, responses, folds = load_tables(DATA, FOLDS_FILE)
    out_dir = NULL_RANKS / "direct"
    out_dir.mkdir(parents=True, exist_ok=True)

    # shuffle s is computed on fold s % 5 -> 200 shuffles per fold
    shuffle_fold = np.arange(N_SHUFFLES) % N_FOLDS
    start = time.time()

    for n_done, drug in enumerate(drugs, 1):
        df = get_drug_rows(drug, responses, folds)
        rng = np.random.default_rng([SEED, drug])      # one seed per drug
        exact = np.zeros((N_SHUFFLES, len(FRACS)))
        related = np.zeros((N_SHUFFLES, len(FRACS)))

        for f in range(N_FOLDS):
            X_tr, y_tr, _, _ = split_fold(df, expr, f)

            # sanity check: the fast version must match the original function on the real responses
            fast = direct_scores_all_tails(X_tr, y_tr, FRACS)
            slow = np.stack([direct_scores(X_tr, y_tr, frac) for frac in FRACS])
            assert np.allclose(fast, slow, atol=1e-8), f"{drug} fold {f}: fast scores differ"

            for s in np.where(shuffle_fold == f)[0]:
                y_shuffled = rng.permutation(y_tr)
                scores = direct_scores_all_tails(X_tr, y_shuffled, FRACS)
                exact[s], related[s] = best_ranks(scores, genes, drug_genes, drug)

        np.savez(out_dir / f"{drug}.npz", exact=exact, related=related, folds=shuffle_fold,
                 fracs=FRACS, n_shuffles=N_SHUFFLES)
        if n_done % 20 == 0 or n_done == len(drugs):
            print(f"{n_done}/{len(drugs)} drugs, {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
