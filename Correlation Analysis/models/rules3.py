import sys, warnings; warnings.filterwarnings("ignore")
sys.argv=['x','/mnt/user-data/uploads/BTP Cuda/Correlation Analysis/out']
import numpy as np, pandas as pd, bench as B
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
X=B.ALL.drop(columns=["is_real"]); SRC=B.SRC; Y=B.Y
TOP=["lts__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active","smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum","smsp__inst_executed_op_shared_atom.sum","smsp__average_warp_latency_per_inst_issued.ratio","sm__maximum_warps_per_active_cycle_pct","launch__registers_per_thread","log2_cluster"]
for thr in (0.9,1.0):
  lab=(Y>np.log2(thr)).astype(int)
  for d in (1,2,3):
    for nm,cols in (("top8",TOP),("all",list(X.columns))):
      m=DecisionTreeClassifier(max_depth=d,min_samples_leaf=40,class_weight="balanced",random_state=0).fit(X.loc[~SRC,cols],lab[~SRC])
      p=m.predict(X.loc[SRC,cols]); s=m.predict_proba(X.loc[SRC,cols])[:,1]; y=lab[SRC]
      tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
      print(f"vapp->real thr{thr} depth{d} {nm}: AUC {roc_auc_score(y,s):.2f} balacc {balanced_accuracy_score(y,p):.2f} TN{tn} FP{fp} FN{fn} TP{tp}")
      if d==2 and nm=="top8": print(export_text(m,feature_names=cols,decimals=3))
