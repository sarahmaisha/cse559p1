import pandas as pd
from pathlib import Path
import numpy as np
import json

path_to_raw_data = Path("raw_datasets")
path_to_curated_data = Path("curated_data")
path_to_cell_lines = path_to_curated_data / "cell_lines"
path_to_drug_targets = path_to_curated_data / "drug_targets"
path_to_drug_responses = path_to_curated_data / "drug_responses"

# Gets a curated gene panel for each cell line, which includes landmark genes and drug targets.
def mapCellLinesToTargetGenes():
    # Get raw data
    response_df = pd.read_excel(path_to_raw_data / "GDSC2_fitted_dose_response_mapped_targets_27Oct23.xlsx")
    landmark_df = pd.read_csv(path_to_raw_data / "LandmarkGenes.txt", sep="\t")
    cell_line_df = pd.read_csv(path_to_raw_data / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")

    # Keep only landmark
    curated_landmark_df = landmark_df[landmark_df['Type'] == 'landmark']
    # bug fix: genes we actually have expression for; columns look like "BRAF (12345)", first column is the cell line ID
    # targets are checked against this (not LandmarkGenes.txt) so a target in DepMap but outside the L1000 file isn't dropped
    depmap_symbols = {col.strip().split()[0] for col in cell_line_df.columns[1:]}
    curated_gene_symbols = set(curated_landmark_df["Symbol"])
    print(f"Number of genes from landmark set: {len(curated_gene_symbols)}")

    # Also get the putative target genes
    putative_target_genes = set()
    exempt_targets = set()
    for index, item in response_df.iterrows():
        val = item["MAPPED_TARGET"]
        if isinstance(val, str):
            # bug fix: add strip each target: GDSC lists them as "PARP1, PARP2", so " PARP2" ( with leading space) never matches and gets removed
            targets = [t.strip() for t in val.split(",") if t.strip()]
            for target in targets:
                # bug fix: keep targets we have DepMap expression for
                if target in depmap_symbols:
                    putative_target_genes.add(target)
                else:
                    exempt_targets.add(target)

    print(f"Found {len(exempt_targets)} exempt targets")
    curated_gene_symbols = curated_gene_symbols.union(putative_target_genes)
    print(f"Number of genes from landmark set + putative targets: {len(curated_gene_symbols)}")

    drop_cols = []
    for index, col in enumerate(cell_line_df.columns):
        if index > 0:
            # Columns look like "BRAF (12345)"
            if col.strip().split()[0] not in curated_gene_symbols:
                drop_cols.append(col)

    cell_line_df = cell_line_df.drop(columns=drop_cols)
    print(f"Result is dataframe with {cell_line_df.shape[0]} items and {cell_line_df.shape[1]} genes")
    cell_line_df.to_csv(path_to_cell_lines / "CellLinesLandmarkGenes.csv", index=False)

# Maps the gene panel of a cell line to a drug and the respective lnc50 concentration
# of that drug needed to kill the cell.
def mapCellLineTolnc50():

    response_df = pd.read_excel(path_to_raw_data / "GDSC2_fitted_dose_response_mapped_targets_27Oct23.xlsx")
    cell_line_df = pd.read_csv(path_to_cell_lines / "CellLinesLandmarkGenes.csv")
    model_df = pd.read_csv(path_to_raw_data / "model.csv")

    response_model_merge = pd.merge(response_df, model_df, left_on="SANGER_MODEL_ID", right_on="SangerModelID").drop(columns=["SangerModelID"])
    response_cell_line_merge = pd.merge(cell_line_df,response_model_merge, left_on=cell_line_df.columns[0], right_on="ModelID")

    response_cell_line_merge = response_cell_line_merge[['SANGER_MODEL_ID', 'DRUG_NAME', 'DRUG_ID', 'LN_IC50', 'ModelID', 'MAPPED_TARGET']]

    for id in response_cell_line_merge['DRUG_ID'].unique():
        drug_specific_responses = response_cell_line_merge[response_cell_line_merge['DRUG_ID'] == id]
        drug_specific_responses.to_csv(path_to_drug_responses / f"{id}.csv", index=False)

    response_cell_line_merge = response_cell_line_merge.sort_values(by="DRUG_ID")
    response_cell_line_merge.to_csv(path_to_drug_responses / "ResponseCellLineMerge.csv", index=False)

def mapCellLineToPutativeTarget():
    """
    Uses ResponseCellLineMerge.csv, keeping only rows where the putative target of the drug is not empty
    """
    response_cell_line_merge = pd.read_csv(path_to_drug_responses / "ResponseCellLineMerge.csv")

    original_length = response_cell_line_merge.shape[0]
    target_cell_line_merge = response_cell_line_merge[response_cell_line_merge["MAPPED_TARGET"].notna() & response_cell_line_merge["MAPPED_TARGET"].str.strip().ne("")]
    final_length = target_cell_line_merge.shape[0]
    print(f"Kept {final_length} out of {original_length} rows")

    target_cell_line_merge = target_cell_line_merge.sort_values(by="DRUG_ID")
    target_cell_line_merge.to_csv(path_to_drug_targets / "TargetCellLineMerge.csv", index=False)

def printStatisticts():
    response_df = pd.read_excel(path_to_raw_data / "GDSC2_fitted_dose_response_mapped_targets_27Oct23.xlsx")
    response_cell_line_merge = pd.read_csv(path_to_drug_responses / "ResponseCellLineMerge.csv")
    target_cell_line_merge = pd.read_csv(path_to_drug_targets / "TargetCellLineMerge.csv")
    cell_line_df = pd.read_csv(path_to_cell_lines / "CellLinesLandmarkGenes.csv")

    with open(path_to_drug_targets / "unmapped_putative_targets.txt", "r") as f:
        unmapped_targets = f.readlines()

    n_response_drugs = response_cell_line_merge["DRUG_ID"].nunique()
    n_mapped_drugs = target_cell_line_merge["DRUG_ID"].nunique()
    n_unmapped_drugs = n_response_drugs - n_mapped_drugs

    n_no_known_target = response_df["PUTATIVE_TARGET"].isna().sum()
    n_curated_genes = cell_line_df.shape[1] - 1
    n_unmapped_targets = len(unmapped_targets)

    print(f"Drugs with cell line responses: {n_response_drugs}")
    print(f"Drugs with mapped target genes: {n_mapped_drugs}")
    print(f"Drugs without mapped target genes: {n_unmapped_drugs}")
    print(f"Drugs without known targets: {n_no_known_target}")
    print(f"Curated genes in cell line dataset: {n_curated_genes}")
    print(f"Unmapped target annotations: {n_unmapped_targets}")



if __name__ == "__main__":
    mapCellLinesToTargetGenes()
    mapCellLineTolnc50()
    mapCellLineToPutativeTarget()
    printStatisticts()
