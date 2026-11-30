import sys, json, warnings; warnings.filterwarnings("ignore")
D=sys.argv[1]; sys.argv=sys.argv[:2]
import numpy as np, pandas as pd, bench as B, lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
B.MODELS["lgb_small"]=lgb.LGBMRegressor(n_estimators=400,num_leaves=15,learning_rate=0.05,subsample=0.8,subsample_freq=1,colsample_bytree=0.4,min_child_samples=25,reg_lambda=5,n_jobs=4,random_state=0,verbose=-1)
B.MODELS["lgb_big"]=lgb.LGBMRegressor(n_estimators=1200,num_leaves=63,learning_rate=0.02,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,min_child_samples=10,n_jobs=4,random_state=0,verbose=-1)
B.MODELS["histgb_d4"]=HistGradientBoostingRegressor(max_iter=600,learning_rate=0.04,max_depth=4,l2_regularization=5.0,min_samples_leaf=30,random_state=0)
B.MODELS["xgb_d3"]=xgb.XGBRegressor(n_estimators=800,max_depth=3,learning_rate=0.03,subsample=0.8,colsample_bytree=0.4,min_child_weight=5,reg_lambda=5,n_jobs=4,random_state=0,verbosity=0)
B.MODELS["ens_boost_svr"]=B.Mean((B.MODELS["histgb"],B.MODELS["lightgbm"],B.MODELS["svr_rbf"]))
B.MODELS["ens_boost"]=B.Mean((B.MODELS["histgb"],B.MODELS["lightgbm"],B.MODELS["xgboost"]))
jobs=[]
for m in ("histgb","lightgbm","xgboost"):
    for w in ("none","balance"):
        for f in ("all","all_noflag","top"):
            jobs.append(dict(model=m,weight=w,fset=f,k=30))
for m in ("lgb_small","lgb_big","histgb_d4","xgb_d3","ens_boost_svr","ens_boost"):
    for w in ("none","balance"): jobs.append(dict(model=m,weight=w,fset="all"))
rows=[]; preds={}
for j in jobs:
    r,p=B.run("real_loao",**j)
    te=B.SRC; y=B.Y[te]; s=p[te]
    for t in (1.0,0.9):
        lab=(y>np.log2(t)).astype(int); yhat=(s>np.log2(t)).astype(int)
        tn,fp,fn,tp=confusion_matrix(lab,yhat,labels=[0,1]).ravel()
        r[f"AUC_gt{t}"]=roc_auc_score(lab,s); r[f"balacc_gt{t}"]=balanced_accuracy_score(lab,yhat); r[f"cm_gt{t}"]=f"TN{tn} FP{fp} FN{fn} TP{tp}"
    rows.append(r); preds[f"{j['model']}|{j['weight']}|{r['features']}"]=p[te]
    print(json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()}),flush=True)
    pd.DataFrame(rows).to_csv("stage2.csv",index=False)
pd.DataFrame(preds).assign(app=B.APP[B.SRC],y=B.Y[B.SRC]).to_csv("stage2_preds.csv",index=False)
