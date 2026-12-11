import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import spearmanr


# builds ridge and dummy regressor and puts vals in a dict
def build_models():
    result={}
    alphas=np.logspace(-2,2,5)
    dummy=DummyRegressor(strategy='mean')
    ridge=make_pipeline(MinMaxScaler(),RidgeCV(alphas=alphas))
    result['dummy']=dummy
    result['ridge']=ridge
    return result

# for each drug
def run_drug(X,y,folds):
    # 5 fold cross val
    results=[]
    # for ridge
    coefs=[]
    # show raw predictions
    predictions=[]
    # to match up train and test set with other models
    for i,(train,tests) in enumerate(PredefinedSplit(test_fold=folds).split()):
        models=build_models()
        X_train=X.iloc[train]
        X_tests=X.iloc[tests]
        y_train=y.iloc[train]
        y_tests=y.iloc[tests]
        for name, model in models.items():
            model.fit(X_train,y_train)
            preds=model.predict(X_tests)
            rmse=root_mean_squared_error(y_tests,preds)
            r2=r2_score(y_tests,preds)
            spearman=spearmanr(y_tests,preds)[0]
            # results holds metrics
            results.append({"model":name, "fold":i, "rmse":rmse,"r2":r2,"spearman":spearman })
            predictions.append(pd.DataFrame({"model":name, "cell_line":X_tests.index, "fold":i, "y_true":y_tests.to_numpy(), "y_preds":preds}))
            # coefs keeps all ridge data
            if name=="ridge":
                coefs.append({"fold":i, "alpha":model[-1].alpha_,"weights":pd.Series(model[-1].coef_,index=X.columns), "bias": model[-1].intercept_})
    return results,coefs,predictions
            
# all drugs are tested 
def all_drugs(data):
    results=[]
    coefs=[]
    predictions=[]
    for drug, (X,y,folds) in data.items():
        drugresults,drugcoefs,drugpredictions=run_drug(X,y,folds)
        for row in drugresults:
            row["drug"]=drug
        for rows in drugcoefs:
            rows["drug"]=drug
        for rowing in drugpredictions:
            rowing["drug"]=drug
        results.extend(drugresults)
        coefs.extend(drugcoefs)
        predictions.extend(drugpredictions)

    return results,coefs,predictions


def rank_genes(drugcoefs):
    # stack fold weights (5, n_gene)
    weights=pd.DataFrame([row["weights"] for row in drugcoefs])

    # average across folds then absolute values so if direction flips across folds get marked down
    meanweight=weights.mean(axis=0).abs()

    # most to least important
    # names in order and score
    return meanweight.sort_values(ascending=False)


# loads data for ridge and dummy
def load_data():
    # on my machine i changed the fold_assignments_team column names to match up, if rerunning add .rename(columns={"drug":"DRUG_ID", "cell_line":"ModelID"})
    folds=pd.read_csv('data/curated_data/folds/fold_assignments_team.csv')
    response=pd.concat([pd.read_csv(f'data/curated_data/drug_responses/{f}.csv') for f in folds["DRUG_ID"].unique()])
    expression=pd.read_csv('data/curated_data/cell_lines/CellLinesLandmarkGenes.csv',index_col=0).rename(columns=lambda c: c.split(" (")[0])

    data={}
    # each unique drug id
    for i in folds["DRUG_ID"].unique():
        folds_d=folds[folds["DRUG_ID"]==i]
        response_d=response[response["DRUG_ID"]==i]
        # merge folds and response by modelid
        merger=folds_d.merge(response_d[["ModelID","LN_IC50"]], on="ModelID",how="inner")
        X=expression.loc[merger["ModelID"]]
        y=merger["LN_IC50"]
        folds_arr=merger["fold"]
        data[i]=(X,y,folds_arr)
        
    return data

# loads target genes for each drug
def load_targets():
    targ=pd.read_csv('data/curated_data/drug_targets/TargetCellLineMerge.csv',usecols=['DRUG_ID','MAPPED_TARGET'])
    return dict(zip(targ["DRUG_ID"],targ["MAPPED_TARGET"].str.split(",")))
    
# checks if target gene in top 10 25 50 and how many target genes in it
def targethit(ranked,target,k=(10,25,50)):
    hit={}
    for i in k:
        topk=set(ranked.index[:i])
        # true if target is among top i genes and false if not
        found=sum(t in topk for t in target)
        hit[f"hit@{i}"]=found>0
        hit[f"found@{i}"]=found
    return hit

def main():
    data=load_data()
    target=load_targets()

    # drugs whose target maps to a gene
    data={d:data[d]for d in target}
    results,coefs,predictions=all_drugs(data)

    
    # rq1
    results_df=pd.DataFrame(results)
    results_df.to_csv("data/results/baseline_all.csv",index=False)

    # save predictions for each model
    preds_df=pd.concat(predictions)
    for name in ["dummy","ridge"]:
        preds_df[preds_df["model"]==name].to_csv(f"data/results/baseline_{name}_predictions.csv",index=False)
        print("Saved", len(preds_df),f"rows to baseline_{name}_predictions.csv.csv")
           


    # rq2
   
    # gene names in expression
    genes=set(next(iter(data.values()))[0].columns)
    recovery=[]
    for d in data:
        drugcoefs=[row for row in coefs if row["drug"]==d]
        ranked=rank_genes(drugcoefs)
        # result with drug id, targets, target in gene panel
        row={"drug":d,"targets":"/".join(target[d]),
             "target_in_expression":any(t in genes for t in target[d])}
        row.update(targethit(ranked,target[d]))
        recovery.append(row)

    recover_df=pd.DataFrame(recovery)
    recover_df.to_csv("data/results/ridge_target_recovery_all.csv",index=False)

    rankings=[]
    for d in data:
        drugcoefs=[row for row in coefs if row["drug"]==d]
        ranked=rank_genes(drugcoefs)
        rankings.append(pd.DataFrame({"drug":d,"gene":ranked.index,"score":ranked.values}))

    rankings_df=pd.concat(rankings)
    rankings_df.to_csv("data/results/ridge_gene_rankings.csv",index=False)


    print("Saved", len(results_df),"rows to baseline_all.csv")
    print("Saved", len(recover_df),"rows to ridge_target_recovery_all.csv")
    print("Saved", len(rankings_df),"rows to ridge_gene_rankings.csv")

if __name__=="__main__":
    main()

        
    