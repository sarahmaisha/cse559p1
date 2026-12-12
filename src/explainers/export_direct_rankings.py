"""Export direct-measurement rankings
The per-fold scores in results/rankings/direct/<drug>.npz are averaged over the 5 folds
(signed mean expression difference), then genes are ranked by |mean|, the same way
ridge_target_rankings.json averages ridge coefficients over folds.

Run after direct_measurement:  cd src && uv run python -m explainers.export_direct_rankings [tail_frac]
"""
import json
import sys

import numpy as np

from config import RESULTS
from explainers.ranking_utils import RANKINGS

TAIL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05


def main():
    rankings = {}
    for path in sorted((RANKINGS / "direct").glob("*.npz")):
        f = np.load(path)
        t = int(np.argmin(np.abs(f["fracs"] - TAIL)))
        assert np.isclose(f["fracs"][t], TAIL), f"tail {TAIL} not in {f['fracs']}"
        mean_score = f["scores"][:, t, :].mean(axis=0)
        order = np.argsort(-np.abs(mean_score), kind="stable")
        rankings[int(path.stem)] = [str(g).split()[0] for g in f["genes"][order]]

    out = RESULTS / f"direct_target_rankings_tail{int(round(TAIL * 100)):02d}.json"
    json.dump(rankings, open(out, "w"), indent=4)
    print(f"wrote {len(rankings)} drugs to {out}")


if __name__ == "__main__":
    main()
