import sys
from pathlib import Path
import pandas as pd

# based off of gnn summarize, have the same for baseline to make it easier to import
# different since we dont have predictions

controls_path=Path("data/drug_list_preliminary_controls.csv")
out=Path("data/results/metrics")
orders=[1558,1017,1507,1909,1593,1054]

# mean and sd of each metric across folds
def per_drug(modelrow):
    tbl=modelrow.groupby("drug")[["spearman","rmse", "r2"]].agg(["mean","std"])
    tbl.columns=[f"{metric}_{stat}" for metric, stat in tbl.columns]
    return tbl

def report_table(tbl,controls):
    names=dict(zip(controls["drug"],controls["name"]))
    labels=dict(zip(controls["drug"],controls["control_label"].str.capitalize()))

    order=[i for i in orders if i in tbl.index]
    rep=tbl.loc[order].round(3)
    rep=rep+0.0
    rep.insert(0,"Control", [labels[d] for d in rep.index])
    rep.index=[f"{names[d]} ({d})"for d in rep.index]
    rep.index.name="Drug (ID)"
    return rep

def main():
    targets_path=Path("data/curated_data/drug_targets/TargetCellLineMerge.csv")
    path=Path(sys.argv[1] if len(sys.argv)>1 else Path("data/results/baseline_all.csv"))
    results=pd.read_csv(path)
    controls=pd.read_csv(controls_path)
    out.mkdir(parents=True,exist_ok=True)

    n=pd.read_csv(targets_path,usecols=["DRUG_ID","DRUG_NAME"]).drop_duplicates()
    drugnames=dict(zip(n["DRUG_ID"],n["DRUG_NAME"]))

    for model in ["ridge","dummy"]:
        tbl=per_drug(results[results["model"]==model])

        # drop spearman for dummy
        if model=="dummy":
            tbl=tbl.drop(columns=["spearman_mean","spearman_std"])

        named=tbl.round(3)
        named.insert(0,"Drug Name",named.index.map(drugnames))
        named.to_csv(out/f"{path.stem}_{model}_per_drug.csv")

        # control table
        report_table(tbl,controls).to_csv(out/f"control_{model}_report_table.csv")

        # all drugs mean and sd
        # mean is average across drugs
        # sd is average fold to fold sd in a drug
        overall=tbl.mean().to_frame().T
        overall.index=["Overall"]
        overall.round(3).to_csv(out/f"{path.stem}_{model}_overall.csv")
if __name__=="__main__":
    main()
        