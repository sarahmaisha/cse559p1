import sys
from pathlib import Path
from math import comb 
import pandas as pd

# target recovery summary that will show the actual hit rate for top 10,25,50 vs. what the expected value would be
out=Path("data/results/metrics")

def recovery_summary(path):
    recov=pd.read_csv(path)
    exp=Path("data/curated_data/cell_lines/CellLinesLandmarkGenes.csv")

    recov=recov[recov["target_in_expression"]]

    # gene names
    genes=set(pd.read_csv(exp,index_col=0,nrows=0).columns.str.split(" (",regex=False).str[0])
    n=len(genes)

    # number of target genes for each drug that are in panel
    num_targ=recov["targets"].str.split("/").apply(lambda t: sum(g in set(genes) for g in t))

    rows=[]
    for top in (10,25,50):
        found=recov[f"found@{top}"]
        hits=recov[f"hit@{top}"].sum()
        # chance random ranking hits a target
        # 1 - none of the targets in top k to get at least 1, average over all drugs
        chance_hit=(1-num_targ.apply(lambda x: comb(n-x,top)/comb(n,top))).mean()
        chance_recall=top/n
        chance_precision=(num_targ/n).mean()
        rows.append({"top_k":top,"n_drugs":len(recov),"hits":hits, "hit_rate":round(hits/len(recov),3), "chance_hit_rate":round(chance_hit,3), "recall":round((found/num_targ).mean(),3),"chance_recall":round(chance_recall,3), "precision":round((found/top).mean(),3),"chance_precision":round(chance_precision,3)})
    return pd.DataFrame(rows)

def main():
    path=Path(sys.argv[1])
    out.mkdir(parents=True,exist_ok=True)
    recovery_summary(path).to_csv(out/f"{path.stem}_summary.csv")
if __name__=="__main__":
    main()
        