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
data/folds/fold_assignments.csv
data/drug_list_preliminary_controls.csv # only for running the control group
```


Only drugs with a putative target that maps to a gene symbol are used (189 drugs).

## Scripts

| Name | Contents|
|---|---|
|`basic_regressor.py`| Loads the data, trains the dummy and Ridge models for every drug, and saves metrics, predictions, and gene rankings|
|`summarize_baseline.py`| Turns per-fold metrics into per-drug and overall tables for ridge and dummy regressor, based off of summarize.py in gnn folder (used in preliminary results when predictions weren't recorded)|
|`target_recovery_data.py`| Computes target recovery (hit rate, recall@k, precision@k) for any model's gene rankings, compared with expected value|



#How to run

Run scripts form the project root: 

```bash
mkdir -p data/results
uv run python basic_regressor.py
uv run python summarize_baseline.py # build summary tables
```
To remove warnings from terminal add -W ignore before script name

Reruns give identical numbers since folds are fixed and RidgeCV has no randomness.

## To run target_recovery_data.py

```bash
uv run python src/dummy-ridge/target_recovery_data.py /path/to/your/file
```
For ridge regressor, path is `data/results/ridge_gene_rankings.csv`

For other models, save a CSV with one row per drug, gene, and gene ranking (ie. SHAP for MLP and GNN)

```
drug, gene, score
1003, ACH , 0.57
```



## Outputs

**from `basic_regressor.py`** in data/results/:

| File | Contents|
|---|---|
|`baseline_all.csv`| RMSE, R^2, and Spearman for each drug/fold/model|
|`baseline_dummy_predictions.csv` and `baseline_ridge_predictions.csv`|Held-out predictions: `cell_ilne`, `fold`, `y_true`, `y_pred`, `drug` 
|`ridge_gene_rankings.csv`| `drug`, `gene`, `score`: Ridge importance of every gene for every drug|
|`ridge_target_recovery_all.csv`| per drug: targets, if target in gene panel, hit at 10/25/50|


**from `summarize_baseline.py`** in data/results/metrics/:


| File | Contents|
|---|---|
|`{ridge,dummy}_per_drug.csv`| mean and SD across folds for every drug with names|
|`{ridge,dummy}_overall.csv`| one row averaged over all drugs (mean: average across drugs; std: average fold-to-fold SD within a drug)|
|`{ridge,dummy}_report_table.csv`| only for 6 control drugs|


**from `target_recovery_data.py`** in data/results/metrics:



| File | Contents|
|---|---|
|`<input>_recovery_summary.csv`| hit rate, recall, and precision at top 10/25/50 vs. the expected rate under a random gene ranking|
|`<input>_recovery_per_drug.csv`| number of each drug's targets found in top 10, 25, and 50 genes|