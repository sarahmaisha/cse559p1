"""Make a LaTeX-ready table: adds 'Drug (ID)' and 'Control' to a *_by_drug.csv summary."""
import sys
from pathlib import Path
import pandas as pd

by_drug = pd.read_csv(sys.argv[1])        # e.g. results/metrics/gnn_real_v3_teamfolds_by_drug.csv
drugs = pd.read_csv(sys.argv[2])          # e.g. data/real_v2/curated_data/drug_list.csv

t = by_drug.merge(drugs[["drug", "name", "control_label"]], on="drug")
t = t.sort_values(["control_label", "name"], ascending=[False, True])   # positives first, then A–Z

table = pd.DataFrame({
    "Drug (ID)": t["name"] + " (" + t["drug"].astype(str) + ")",
    "Control": t["control_label"].str.capitalize(),
    "Spearman": [f"{m:.2f} ± {s:.2f}" for m, s in zip(t["spearman_mean"], t["spearman_std"])],
    "RMSE":     [f"{m:.2f} ± {s:.2f}" for m, s in zip(t["rmse_mean"], t["rmse_std"])],
    "R²":       [f"{m:.2f} ± {s:.2f}" for m, s in zip(t["r2_mean"], t["r2_std"])],

})

out = Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem.replace("_by_drug", "") + "_report_table.csv")
table.to_csv(out, index=False)
print(table.to_string(index=False))
print("saved", out)
