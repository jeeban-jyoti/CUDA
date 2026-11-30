import sys, warnings; warnings.filterwarnings("ignore")
sys.argv=['x','/mnt/user-data/uploads/BTP Cuda/Correlation Analysis/out']
import numpy as np, pandas as pd, bench as B
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
X=B.ALL.drop(columns=["is_real"]); Y=B.Y; SRC=B.SRC; APP=B.APP
real_apps=B.R.group.unique()
def evaluate(make, thr, cols, weight_real=True):
    lab=(Y>np.log2(thr)).astype(int); pred=np.zeros(len(Y)); prob=np.zeros(len(Y))
    for a in real_apps:
        te=SRC&(APP==a); tr=~te
        w=np.where(SRC[tr],0.5/SRC[tr].sum(),0.5/(~SRC[tr]).sum())*tr.sum() if weight_real else None
        m=make(); m.fit(X.loc[tr,cols],lab[tr],sample_weight=w)
        prob[te]=m.predict_proba(X.loc[te,cols])[:,1]; pred[te]=prob[te]>=0.5
    y=lab[SRC]; p=pred[SRC]; s=prob[SRC]
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(threshold=thr,features=len(cols),AUC=roc_auc_score(y,s),bal_acc=balanced_accuracy_score(y,p),TN=tn,FP=fp,FN=fn,TP=tp)
TOP8=["lts__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active",
"smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum",
"smsp__inst_executed_op_shared_atom.sum","smsp__average_warp_latency_per_inst_issued.ratio","sm__maximum_warps_per_active_cycle_pct","launch__registers_per_thread","log2_cluster"]
rows=[]
for thr in (1.0,0.9):
    for depth in (1,2,3):
        for name,cols in (("all",list(X.columns)),("top8+cluster",TOP8)):
            r=evaluate(lambda: DecisionTreeClassifier(max_depth=depth,min_samples_leaf=40,class_weight="balanced",random_state=0),thr,cols)
            rows.append(dict(rule=f"tree depth {depth}",feats=name,**r)); print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv("rules_eval.csv",index=False)
# final rules fitted on everything (equal weight real/vapp), for the report
for thr in (1.0,0.9):
  for depth,cols in ((2,list(X.columns)),(3,list(X.columns)),(2,TOP8),(3,TOP8)):
    lab=(Y>np.log2(thr)).astype(int); w=np.where(SRC,0.5/SRC.sum(),0.5/(~SRC).sum())*len(Y)
    m=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=40,class_weight="balanced",random_state=0).fit(X[cols],lab,sample_weight=w)
    print(f"\n=== thr {thr} depth {depth} feats {len(cols)} (values are slog10 = log10(1+x)) ===")
    print(export_text(m,feature_names=cols,show_weights=True,decimals=3))
