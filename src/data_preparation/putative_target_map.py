import pandas as pd
from pathlib import Path
import json
import mygene

path_to_raw_data = Path("raw_datasets")
path_to_curated_data = Path("curated_data")
path_to_cell_lines = path_to_curated_data / "cell_lines"
path_to_drug_targets = path_to_curated_data / "drug_targets"
path_to_drug_responses = path_to_curated_data / "drug_responses"


def map_to_HGNC():
    gdsc2 = pd.read_excel( path_to_raw_data / "GDSC2_fitted_dose_response_27Oct23.xlsx")
    raw_targets = gdsc2["PUTATIVE_TARGET"].dropna().unique()

    tokens = set()
    for entry in raw_targets:
        for item in entry.split(","):
            tokens.add(item.strip())

    mg = mygene.MyGeneInfo()
    results = mg.querymany(list(tokens),scopes="symbol,alias,prev_symbol",fields="symbol,HGNC",species="human",returnall=True)

    # Retains top hit per query
    mapping = {}
    for res in results['out']:
        query = res["query"]
        if query not in mapping and "symbol" in res:
            mapping[query] = res["symbol"]

    # For missing genes, record their split version
    missing_names = results['missing']


    with open(path_to_drug_targets / "putative_target_hgnc_map.json", "w") as f:
        json.dump(mapping, f, indent=4)

    with open(path_to_drug_targets / "unmapped_putative_targets.txt", "w") as f:
            for m in missing_names:
                f.write(f"{m},\n")

def add_mappings_from_hugo_msc():
    hugo = pd.read_csv( path_to_drug_targets / "hgnc-symbol-check.csv")
    with open(path_to_drug_targets / "putative_target_hgnc_map.json", "r") as f:
        mappings = json.load(f)

    for _, row in hugo.iterrows():
        if row["Match type"] == "Alias symbol" or row["Match type"] == "Approved symbol":
            mappings[row["Input"]] = row["Approved symbol"]

    with open(path_to_drug_targets / "putative_target_hgnc_map.json", "w") as f:
        json.dump(mappings, f, indent=4)

def add_putative_map_column_to_df():
    gdsc2 = pd.read_excel( path_to_raw_data / "GDSC2_fitted_dose_response_27Oct23.xlsx" )
    with open(path_to_drug_targets / "putative_target_hgnc_map.json", "r") as f:
        mappings = json.load(f)

    gdsc2["MAPPED_TARGET"] = ""
    for row in gdsc2.itertuples():
        pt = row.PUTATIVE_TARGET
        if pd.notna(pt):
            mapped_vals = set()
            for target in pt.split(","):
                target = target.strip()
                if target in mappings:
                    mapped_vals.add(mappings[target])
        gdsc2.loc[row.Index, "MAPPED_TARGET"] = ",".join(mapped_vals)

    gdsc2.to_excel(path_to_raw_data / "GDSC2_fitted_dose_response_mapped_targets_27Oct23.xlsx")

if __name__ == "__main__":
    add_putative_map_column_to_df()