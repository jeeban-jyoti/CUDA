#!/usr/bin/env python3
"""Can the baseline metrics predict log2 DSM speedup? Grouped cross-validation on real,
vapp and combined pairs, plus vapp->real transfer. Needs scikit-learn.
Run after correlate_dsm.py:  python3 predict_test.py   -> out/prediction_test.csv
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from pathlib import Path
D=str(Path(__file__).resolve().parent / "out") + "/"  # pairs_used_*.csv written by correlate_dsm.py
R=pd.read_csv(D+"pairs_used_real.csv"); V=pd.read_csv(D+"pairs_used_vapp.csv")
mets=[c for c in R.columns if c.startswith("base__") and c in V.columns]
def X(df):
    x=df[mets].apply(lambda s: np.sign(s)*np.log10(1+s.abs()))
    x["log2_cluster"]=np.log2(df.cluster_size); return x
C=pd.concat([R[V.columns.intersection(R.columns)],V[V.columns.intersection(R.columns)]],ignore_index=True)
TOP8=["lts__throughput.avg.pct_of_peak_sustained_elapsed","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum","smsp__inst_executed_op_shared_atom.sum","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","sm__warps_active.avg.pct_of_peak_sustained_active","smsp__average_warp_latency_per_inst_issued.ratio","launch__registers_per_thread","sm__maximum_warps_per_active_cycle_pct"]
def score(y,p,name):
    rho=pd.Series(y).rank().corr(pd.Series(p).rank())
    r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum()
    mae=np.abs(y-p).mean(); fx=np.abs(2**(np.abs(y-p))).mean()
    pos=(y>0); auc=roc_auc_score(pos,p) if 0<pos.sum()<len(y) else np.nan
    acc=((p>0)==pos).mean()
    within=(np.abs(y-p)<np.log2(1.25)).mean()
    return dict(test=name,spearman=rho,R2=r2,MAE_log2=mae,within25pct=within,sign_acc=acc,AUC_faster=auc,n=len(y),n_faster=int(pos.sum()))
def models():
    return {"ExtraTrees(all 100)":lambda: ExtraTreesRegressor(400,min_samples_leaf=3,n_jobs=-1,random_state=0),
            "Ridge(top-8 + cluster)":lambda: make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,13)))}
def cv(df,groups,label,k=5):
    x=X(df).fillna(X(df).median()); y=df.log2_speedup.values; out=[]
    g=pd.Series(groups).astype("category").cat.codes.values
    k=min(k,len(set(g)))
    for mn,mk in models().items():
        cols=list(x.columns) if "Extra" in mn else [f"base__{m}" for m in TOP8]+["log2_cluster"]
        p=np.zeros(len(y))
        for tr,te in GroupKFold(k).split(x,y,g):
            m=mk(); m.fit(x.iloc[tr][cols],y[tr]); p[te]=m.predict(x.iloc[te][cols])
        out.append({"model":mn,**score(y,p,label)})
    return out
def transfer(a,b,label):
    xa,xb=X(a),X(b); med=xa.median(); xa,xb=xa.fillna(med),xb.fillna(med); out=[]
    for mn,mk in models().items():
        cols=list(xa.columns) if "Extra" in mn else [f"base__{m}" for m in TOP8]+["log2_cluster"]
        m=mk(); m.fit(xa[cols],a.log2_speedup); p=m.predict(xb[cols])
        out.append({"model":mn,**score(b.log2_speedup.values,p,label)})
    return out
rows=[]
rows+= [dict(r,dataset="real") for r in cv(R,R.group+R.config.str.split().str[1:].str.join(" ").fillna(""),"unseen sizes of seen apps")]
rows+= [dict(r,dataset="real") for r in cv(R,R.group,"unseen apps (leave-app-out, 5 folds)")]
rows+= [dict(r,dataset="vapp") for r in cv(V,V.config,"unseen vapps (grouped by vapp)")]
rows+= [dict(r,dataset="vapp") for r in cv(V,V.group,"unseen patterns (leave-pattern-out)",8)]
cg=C.source+":"+C.config.astype(str)
rows+= [dict(r,dataset="combined") for r in cv(C,cg,"unseen configs, grouped")]
rows+= [dict(r,dataset="combined") for r in cv(C,C.source+":"+C.group,"unseen apps/patterns")]
rows+= [dict(r,dataset="vapp->real") for r in transfer(V,R,"train vapp, test real")]
rows+= [dict(r,dataset="real->vapp") for r in transfer(R,V,"train real, test vapp")]
# combined, scored on real only, leave-app-out with vapps always in train
x=X(C).fillna(X(C).median()); y=C.log2_speedup.values; isr=(C.source=="real").values; p=np.full(len(y),np.nan)
for app in R.group.unique():
    te=isr&(C.group==app).values; m=ExtraTreesRegressor(400,min_samples_leaf=3,n_jobs=-1,random_state=0); m.fit(x[~te],y[~te]); p[te]=m.predict(x[te])
rows.append({"model":"ExtraTrees(all 100)","dataset":"combined->real",**score(y[isr],p[isr],"vapps + other real apps, test held-out real app")})
o=pd.DataFrame(rows); o=o[["dataset","test","model","spearman","R2","MAE_log2","within25pct","sign_acc","AUC_faster","n","n_faster"]]
pd.set_option("display.width",250); print(o.to_string(index=False,float_format=lambda v:f"{v:.2f}"))
o.to_csv(D + "prediction_test.csv",index=False)
print("baseline: predict-the-mean has R2=0, spearman=0. real std log2:",R.log2_speedup.std().round(2),"vapp:",V.log2_speedup.std().round(2))
