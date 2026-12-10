"""
Script for establishing the analysis setup.
filter drugs, shuffle test subset, and related genes for each drug.

Run:  cd src && uv run python -m explainers.analysis_setup
"""
import json

import numpy as np
import pandas as pd

from config import DATA, RESULTS

# --- decisions : may need to change? ---
STRING_MIN_SCORE = 900
# number of drugs that get the deep-model shuffle test
N_SHUFFLE_DRUGS = 25
# fixed seed
SHUFFLE_SEED = 559
CONTROLS = [1909, 1017, 1558, 1507, 1054, 1593]

OUT = RESULTS / "analysis"


def panel_genes():
    # gene symbols in expression-column order
    cols = pd.read_csv(DATA / "cell_lines" / "CellLinesLandmarkGenes.csv", nrows=0, index_col=0).columns
    return [c.split()[0] for c in cols]


def drug_targets(genes):
    t = pd.read_csv(DATA / "drug_targets" / "TargetCellLineMerge.csv", usecols=["DRUG_ID", "MAPPED_TARGET"])
    t = t.drop_duplicates()
    in_panel = set(genes)
    targets = {}
    for drug, mapped in zip(t["DRUG_ID"], t["MAPPED_TARGET"]):
        # keep only filtered targetd
        keep = [g.strip() for g in str(mapped).split(",") if g.strip() in in_panel]
        if keep:
            targets[int(drug)] = sorted(set(keep))
    return targets


def string_neighbours(min_score):
    # use interaction edges
    edges = json.load(open(DATA / "interactions" / "interaction_edges.json"))
    nbrs = {}
    for a, b, score in edges:
        if score < min_score:
            continue
        a, b = a.split()[0], b.split()[0]
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)
    return nbrs


def main():
    genes = panel_genes()
    targets = drug_targets(genes)
    nbrs = string_neighbours(STRING_MIN_SCORE)

    responses = pd.read_csv(DATA / "drug_responses" / "responses.csv")
    n_cells = responses.groupby("drug").size()

    # analysis drugs = drugs with a target in the panel AND response data
    drugs = sorted(d for d in targets if d in n_cells.index)

    drug_genes = {}
    rows = []
    for d in drugs:
        T = set(targets[d])
        # !!!related dfinition!!! = direct STRING interactors of any target, minus the targets themselves -  need to put in report - important
        related = set().union(*(nbrs.get(g, set()) for g in T)) - T
        drug_genes[str(d)] = {"targets": sorted(T), "related": sorted(related)}
        rows.append({"drug": d, "targets": ",".join(sorted(T)), "n_targets": len(T),
                     "n_related": len(related), "n_cells": int(n_cells[d])})

    # shuffle subset: all controls that are analysis drugs, then fill to 25 at random
    controls = [d for d in CONTROLS if d in drugs]
    rest = [d for d in drugs if d not in controls]
    rng = np.random.default_rng(SHUFFLE_SEED)
    picked = rng.choice(rest, size=N_SHUFFLE_DRUGS - len(controls), replace=False)
    shuffle_drugs = sorted(controls + [int(d) for d in picked])

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "analysis_drugs.csv", index=False)
    pd.DataFrame({"drug": shuffle_drugs, "is_control": [d in controls for d in shuffle_drugs]}) \
        .to_csv(OUT / "shuffle_drugs.csv", index=False)
    json.dump({"string_min_score": STRING_MIN_SCORE, "genes": genes, "drugs": drug_genes},
              open(OUT / "drug_genes.json", "w"), indent=1)

    sizes = np.array([r["n_related"] for r in rows])
    print(f"{len(drugs)} analysis drugs | {len(shuffle_drugs)} shuffle drugs "
          f"({len(controls)} controls) | related genes per drug: median {np.median(sizes):.0f}, "
          f"max {sizes.max()}, none for {np.sum(sizes == 0)} drugs")
    print("shuffle drugs:", shuffle_drugs)


if __name__ == "__main__":
    main()
