# Dummy and Ridge Regressor
## Setup
Requires **Python 3.14** and [uv](https://docs.astral.sh/uv/). From the repo root:
```bash
uv sync
```

Dependencies are installed from the repository`s `pyproject.toml` and `uv.lock`.

## dummy-ridge pipeline (`src/dummy-ridge/`)

### Required files
- **Download curated_data.tar and fold_assignments.csv:** [https://drive.google.com/drive/folders/1iMITmJMri_N8v_ozLLIymE5zlmwjsLNl?usp=share_link]

- Exract curated_data.tar: `tar -xf curated_data.tar`

The scripts expect the following files under the respective folders:

```
data/curated_data
├── cell_lines/CellLinesLandmarkGenes.csv
├── drug_targets/TargetCellLineMerge.csv
├── /responses/<DRUG_ID>.csv
data/fold_assignments.csv
```

Only drugs with a putative target that maps to a gene symbol are used (189 drugs).

#How to run

Run scripts form the project root: 

```bash
mkdir -p data/results
uv run python basic_regressor.py
uv run python summarize_baseline.py # build summary tables
```
To remove warnings from terminal add -W ignore before script name

Reruns give identical numbers since folds are fixed and RidgeCV has no randomness.

## Outputs

from `basic_regressor.py` in data/results/:

`baseline_all.csv`: RMSE, R^2, and Spearman for each drug/fold/model

`baseline_dummy_predictions.csv` and `baseline_ridge_predictions.csv`: Held-out predictions: `cell_ilne`, `fold`, `y_true`, `y_pred`, `drug` 
`ridge_target_recovery_all.csv` : per drug: targets, if target in gene panel, hit at 10/25/50


from `basic_regressor.py` in data/results/metrics/:

`{ridge,dummy}_per_drug.csv`: mean and SD across folds for every drug with names

`{ridge,dummy}_overall.csv`: one row averaged over all drugs

-  mean: average across drugs   
- std: average fold-to-fold SD within a drug

`ridge_recovery_summary.csv` |percent of drugs with a target hit at top 10/25/50 vs. the expected rate under a random gene ranking