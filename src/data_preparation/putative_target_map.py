import pandas as pd
from pathlib import Path
import json
import mygene
from collections import defaultdict

path_to_raw_data = Path("raw_datasets")
path_to_curated_data = Path("curated_data")
path_to_cell_lines = path_to_curated_data / "cell_lines"
path_to_drug_targets = path_to_curated_data / "drug_targets"
path_to_drug_responses = path_to_curated_data / "drug_responses"


def map_to_HGNC():
    gdsc2 = pd.read_excel( path_to_raw_data / "GDSC2_fitted_dose_response_27Oct23.xlsx")
    raw_targets = gdsc2["PUTATIVE_TARGET"].dropna().unique()
    mapping = defaultdict(list)

    tokens = set()
    for entry in raw_targets:
        for item in entry.split(","):
            tokens.add(item.strip())

    mg = mygene.MyGeneInfo()
    results = mg.querymany(list(tokens),scopes="symbol,alias,prev_symbol",fields="symbol,HGNC,alias,prev_symbol,name",species="human",returnall=True)

    for result in results["out"]:
        query = result["query"]

        if result.get("notfound"):
            continue

        symbol = result.get("symbol", "")
        # Exact official symbol match
        if query.casefold() == symbol.casefold():
            print(query, "EXACT SYMBOL MATCH")
            mapping[query].append(result['symbol'])

        # Exact alias match
        elif query.casefold() in [a.casefold() for a in result.get("alias", [])]:
            print(query, "EXACT ALIAS MATCH")
            mapping[query].append(result['symbol'])

        # Exact previous symbol match
        elif query.casefold() in [p.casefold() for p in result.get("prev_symbol", [])]:
            print(query, "EXACT PREVIOUS SYMBOL MATCH")
            mapping[query].append(result['symbol'])

        else:
            print(query, "SOMETHING ELSE")


        with open(path_to_drug_targets / "putative_target_hgnc_map.json", "w") as f:
            json.dump(mapping, f, indent=4)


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
                # Exclude multivalued targets for simplicity
                if target in mappings and len(mappings[target]) < 2:
                    mapped_vals.add(mappings[target][0])
        gdsc2.loc[row.Index, "MAPPED_TARGET"] = ",".join(mapped_vals)

    gdsc2.to_excel(path_to_raw_data / "GDSC2_fitted_dose_response_mapped_targets_27Oct23.xlsx")

if __name__ == "__main__":
    map_to_HGNC()
    add_putative_map_column_to_df()