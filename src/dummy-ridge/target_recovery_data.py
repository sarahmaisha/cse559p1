import sys
from pathlib import Path
from math import comb 
import pandas as pd

# target recovery summary that will show the actual hit rate for top 10,25,50 vs. what the expected value would be
out=Path("data/results/metrics")
exp=Path("data/curated_data/cell_lines/CellLinesLandmarkGenes.csv")
targets_path=Path("data/curated_data/drug_targets/TargetCellLineMerge.csv")


def load_target():
    t=pd.read_csv(targets_path,usecols=["DRUG_ID","MAPPED_TARGET"]).drop_duplicates()
    return dict(zip(t["DRUG_ID"],t["MAPPED_TARGET"].str.split(",")))

def recovery_summary(path):
    rank=pd.read_csv(path)
    targets=load_target()
    # gene names
    genes=set(pd.read_csv(exp,index_col=0,nrows=0).columns.str.split(" (",regex=False).str[0])
    n=len(genes)

    # targets in top k
    per_drug=[]
    for d,g in rank.groupby("drug"):
        t=[x for x in targets.get(d,[]) if x in genes]
        if not t:
            continue
        order=g.sort_values("score",ascending=False)["gene"].tolist()
        row={"drug":d, "n_targets":len(t)}
        for k in (10,25,50):
            row[f"found@{k}"]=len(set(order[:k])&set(t))
        per_drug.append(row)
    per_drug=pd.DataFrame(per_drug)

    rows=[]
    for top in (10,25,50):
        found=per_drug[f"found@{top}"]
        num_targ=per_drug["n_targets"]
        
        hits=(found>0).sum()

        # chance random ranking hits a target
        # 1 - none of the targets in top k to get at least 1, average over all drugs
        chance_hit=(1-num_targ.apply(lambda x: comb(n-x,top)/comb(n,top))).mean()
        chance_recall=top/n
        chance_precision=(num_targ/n).mean()
        rows.append({"top_k":top,"n_drugs":len(per_drug),"hits":hits, "hit_rate":round(hits/len(per_drug),4), "chance_hit_rate":round(chance_hit,4), "recall":round((found/num_targ).mean(),4),"chance_recall":round(chance_recall,4), "precision":round((found/top).mean(),4),"chance_precision":round(chance_precision,4)})
    return pd.DataFrame(rows),per_drug

def main():
    path=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    summary,per_drug=recovery_summary(path)
    summary.to_csv(out/f"{path.stem}_summary.csv",index=False)
    per_drug.to_csv(out/f"{path.stem}_recovery_per_drug.csv",index=False)

if __name__=="__main__":
    main()
        