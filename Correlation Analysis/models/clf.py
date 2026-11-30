#!/usr/bin/env python3
"""Will the DSM version be faster? Binary classifiers on baseline ncu metrics.
label = speedup > T (T = 1.0, and 0.9 so the real apps have enough positives).
Same held-out splits as bench.py. Class weights are balanced; decision threshold 0.5."""
import sys, json, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.argv = sys.argv[:2]
import bench as B
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix, average_precision_score
import xgboost as xgb, lightgbm as lgb
std = B.std
CLF = {
 "logistic": std(LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)),
 "knn15": std(KNeighborsClassifier(15, weights="distance")),
 "tree_d6": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=0),
 "rf": RandomForestClassifier(400, min_samples_leaf=2, max_features=0.33, class_weight="balanced_subsample", n_jobs=4, random_state=0),
 "extratrees": ExtraTreesClassifier(400, min_samples_leaf=2, max_features=0.5, class_weight="balanced", n_jobs=4, random_state=0),
 "histgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0),
 "xgboost": xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, min_child_weight=3, n_jobs=4, random_state=0, verbosity=0),
 "lightgbm": lgb.LGBMClassifier(n_estimators=500, num_leaves=31, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, class_weight="balanced", n_jobs=4, random_state=0, verbose=-1),
 "mlp": std(MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0)),
 "svc_rbf": std(SVC(C=1.0, class_weight="balanced", probability=True, random_state=0)),
}
def proba(m, X): return m.predict_proba(X)[:, 1]
def fitc(name, X, y):
    m = clone(CLF[name])
    if name == "xgboost":
        m.set_params(scale_pos_weight=max((y == 0).sum() / max((y == 1).sum(), 1), 1e-3))
    if name in ("knn15", "mlp"):   # no class weights: oversample positives
        pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
        if 0 < len(pos) < len(neg):
            rs = np.random.RandomState(0); pos = rs.choice(pos, len(neg), replace=True)
        idx = np.r_[pos, neg]; return m.fit(X[idx], y[idx])
    return m.fit(X, y)
def run(proto, model, thr):
    t = time.time(); lab = (B.Y > np.log2(thr)).astype(int); p = np.full(len(lab), np.nan); used = []
    for tr, te in B.folds(proto):
        X = B.ALL.values
        if lab[tr].sum() == 0: p[te] = 0; used.append(te); continue
        if model == "ens":
            ps = [proba(fitc(n, X[tr], lab[tr]), X[te]) for n in ("extratrees", "lightgbm", "logistic")]
            p[te] = np.mean(ps, axis=0)
        else:
            p[te] = proba(fitc(model, X[tr], lab[tr]), X[te])
        used.append(te)
    te = np.concatenate(used); y, s = lab[te], p[te]; yhat = (s >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(protocol=proto, model=model, threshold=thr, n=len(y), n_fast=int(y.sum()),
                AUC=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
                PR_AUC=average_precision_score(y, s) if y.sum() else np.nan,
                bal_acc=balanced_accuracy_score(y, yhat), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                recall_fast=tp / max(tp + fn, 1), precision_fast=tp / max(tp + fp, 1), secs=round(time.time() - t, 1)), s
if __name__ == "__main__":
    out = "clf_results.csv"; rows = []
    for thr in (1.0, 0.9):
        for proto in ("real_loao", "vapp_lopo", "realonly_loao"):
            for m in list(CLF) + ["ens"]:
                r, _ = run(proto, m, thr); rows.append(r)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
