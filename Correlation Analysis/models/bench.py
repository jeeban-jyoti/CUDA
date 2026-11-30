#!/usr/bin/env python3
"""Model bake-off: predict log2 DSM speedup from baseline ncu metrics.
Protocols:
  real_loao      leave one real app out; train = all vapps + other 31 real apps   (the honest one)
  realonly_loao  leave one real app out; train = other real apps only
  vapp_lopo      leave one vapp pattern out; train = other vapp patterns
  vapp_kfold     5 folds grouped by vapp (unseen vapp, known pattern)
"""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.base import BaseEstimator, RegressorMixin, clone
import xgboost as xgb, lightgbm as lgb

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out"
R = pd.read_csv(D / "pairs_used_real.csv"); V = pd.read_csv(D / "pairs_used_vapp.csv")
METS = [c for c in R.columns if c.startswith("base__") and c in V.columns]

def feats(df, is_real):
    x = df[METS].apply(lambda s: np.sign(s) * np.log10(1 + s.abs()))
    x.columns = [c[6:] for c in x.columns]
    x["log2_cluster"] = np.log2(df.cluster_size.values)
    x["is_real"] = float(is_real)
    return x
XR, XV = feats(R, 1), feats(V, 0)
ALL = pd.concat([XR, XV], ignore_index=True)
Y = np.r_[R.log2_speedup.values, V.log2_speedup.values]
SRC = np.r_[np.ones(len(R)), np.zeros(len(V))].astype(bool)
APP = np.r_[R.group.values, ("v:" + V.group).values]
VAPPID = np.r_[R.group.values, V.config.values]
# drop metrics constant everywhere
keep = [c for c in ALL.columns if ALL[c].nunique() > 1]
ALL = ALL[keep]; ALL = ALL.fillna(ALL.median())

class KMeansLocal(BaseEstimator, RegressorMixin):
    """k-means on standardized features, then a ridge model per cluster."""
    def __init__(self, k=8): self.k = k
    def fit(self, X, y, sample_weight=None):
        self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.km = KMeans(self.k, n_init=5, random_state=0).fit(Z)
        self.glob = RidgeCV(alphas=np.logspace(-2, 3, 11)).fit(Z, y, sample_weight=sample_weight)
        self.loc = {}
        for c in range(self.k):
            m = self.km.labels_ == c
            if m.sum() >= 30:
                self.loc[c] = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Z[m], y[m], sample_weight=None if sample_weight is None else sample_weight[m])
        return self
    def predict(self, X):
        Z = self.sc.transform(X); lab = self.km.predict(Z); p = self.glob.predict(Z)
        for c, m in self.loc.items():
            s = lab == c
            if s.any(): p[s] = m.predict(Z[s])
        return p

class Mean(BaseEstimator, RegressorMixin):
    def __init__(self, models=()): self.models = models
    def fit(self, X, y, sample_weight=None):
        self.f = [fit(clone(m), X, y, sample_weight) for m in self.models]; return self
    def predict(self, X): return np.mean([m.predict(X) for m in self.f], axis=0)

def std(m): return make_pipeline(StandardScaler(), m)
MODELS = {
    "ridge": std(RidgeCV(alphas=np.logspace(-2, 4, 13))),
    "elasticnet": std(ElasticNetCV(l1_ratio=[.2, .5, .9], cv=3, max_iter=5000)),
    "knn15": std(KNeighborsRegressor(15, weights="distance")),
    "tree_d6": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=0),
    "rf": RandomForestRegressor(400, min_samples_leaf=2, max_features=0.33, n_jobs=4, random_state=0),
    "extratrees": ExtraTreesRegressor(400, min_samples_leaf=2, max_features=0.5, n_jobs=4, random_state=0),
    "gbr": GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0),
    "histgb": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0),
    "xgboost": xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5, min_child_weight=3, reg_lambda=1.0, n_jobs=4, random_state=0, verbosity=0),
    "lightgbm": lgb.LGBMRegressor(n_estimators=600, num_leaves=31, learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, min_child_samples=10, n_jobs=4, random_state=0, verbose=-1),
    "mlp": std(MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, max_iter=600, early_stopping=True, random_state=0)),
    "svr_rbf": std(SVR(C=3.0, epsilon=0.1, gamma="scale")),
    "kmeans_local_ridge": KMeansLocal(8),
}
MODELS["ens_trees"] = Mean((MODELS["extratrees"], MODELS["xgboost"], MODELS["lightgbm"]))
MODELS["ens_mixed"] = Mean((MODELS["extratrees"], MODELS["xgboost"], MODELS["svr_rbf"], MODELS["ridge"]))

def fit(m, X, y, w):
    if w is None: return m.fit(X, y)
    try:
        if hasattr(m, "steps"):
            return m.fit(X, y, **{m.steps[-1][0] + "__sample_weight": w})
        return m.fit(X, y, sample_weight=w)
    except TypeError:
        return m.fit(X, y)   # knn / mlp have no sample weights

def select_top(X, y, k):
    r = X.rank().corrwith(pd.Series(y, index=X.index).rank()).abs().fillna(0)
    cols = list(r.drop(["is_real", "log2_cluster"], errors="ignore").sort_values(ascending=False).index[:k])
    return cols + ["log2_cluster", "is_real"]

def folds(proto):
    idx = np.arange(len(Y))
    if proto in ("real_loao", "realonly_loao"):
        for a in R.group.unique():
            te = idx[SRC & (APP == a)]
            tr = idx[(APP != a) & (SRC if proto == "realonly_loao" else True)]
            yield tr, te
    elif proto == "vapp_lopo":
        for p in V.group.unique():
            yield idx[~SRC & (APP != "v:" + p)], idx[~SRC & (APP == "v:" + p)]
    elif proto == "vapp_kfold":
        vi = idx[~SRC]
        for tr, te in GroupKFold(5).split(vi, groups=VAPPID[vi]):
            yield vi[tr], vi[te]

def score(y, p, apps):
    rho = pd.Series(p).rank().corr(pd.Series(y).rank())
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    mae = np.abs(y - p).mean()
    df = pd.DataFrame({"y": y, "p": p, "a": apps})
    per = df.groupby("a").apply(lambda g: g.y.rank().corr(g.p.rank()) if len(g) > 3 else np.nan)
    pos = y > 0
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(pos, p) if 0 < pos.sum() < len(y) else np.nan
    return dict(rho=rho, R2=r2, MAE_log2=mae, x_err=2 ** mae, within25=float((np.abs(y - p) < np.log2(1.25)).mean()),
                within_app_rho=float(per.median()), AUC_faster=auc, n=len(y))

def run(proto, model, fset="all", weight="none", k=20):
    t = time.time(); p = np.full(len(Y), np.nan); used = []
    for tr, te in folds(proto):
        X = ALL.iloc[tr]
        cols = list(ALL.columns) if fset == "all" else select_top(X, Y[tr], k)
        if fset == "all_noflag": cols = [c for c in ALL.columns if c != "is_real"]
        w = None
        if weight == "balance":   # real and vapp get equal total weight
            s = SRC[tr]; w = np.where(s, 0.5 / max(s.sum(), 1), 0.5 / max((~s).sum(), 1)) * len(tr)
        m = fit(clone(MODELS[model]), X[cols].values, Y[tr], w)
        p[te] = m.predict(ALL.iloc[te][cols].values); used.append(te)
    te = np.concatenate(used)
    return dict(protocol=proto, model=model, features=fset if fset != "top" else f"top{k}", weight=weight,
                **score(Y[te], p[te], APP[te]), secs=round(time.time() - t, 1)), p

if __name__ == "__main__":
    plan = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else D / "model_bench.csv"
    rows = []
    for job in plan:
        r, _ = run(**job); rows.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
