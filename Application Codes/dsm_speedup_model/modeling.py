"""Feature pipeline, model zoo and scoring used by 03_train_model.py,
04_model_stats.py and 05_predict.py. Kept in its own module so a saved
model (joblib) can be loaded again by the other scripts."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import DESIGN_COLS, is_noise_metric, metric_columns, signed_log


# Scale-free metrics: utilisation %, per-cycle rates, ratios, launch config.
# They describe *how* a kernel uses the GPU independent of problem size,
# which is what should transfer between kernels.
RATE_RE = re.compile(r"pct|per_cycle|ratio|per_second|per_warp|per_request|per_inst|_rate|"
                     r"^launch__|hit_rate|efficiency")


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """DataFrame -> numeric matrix.

    * keeps the DSM design columns (cluster size, remote read/write/...)
    * keeps baseline metrics that are not noise, mostly present and varying
      *in the training fold*
    * log-compresses them (sign(x)*log10(1+|x|)), fills gaps with the
      training-fold median
    * optionally keeps only the k metrics with the highest |Spearman rho|
      to the target in the training fold, skipping near-duplicates
    Everything is learned inside the fold, so CV scores have no leakage.
    """

    def __init__(self, k=None, use_metrics=True, use_design=True, dedupe=0.95,
                 max_nan_frac=0.2, metric_kind="all"):
        self.k = k
        self.metric_kind = metric_kind
        self.use_metrics = use_metrics
        self.use_design = use_design
        self.dedupe = dedupe
        self.max_nan_frac = max_nan_frac

    @staticmethod
    def _numeric(X: pd.DataFrame, cols: list[str]) -> np.ndarray:
        sub = X.reindex(columns=cols)
        if not all(np.issubdtype(t, np.number) for t in sub.dtypes):
            sub = sub.apply(pd.to_numeric, errors="coerce")
        return sub.to_numpy(dtype=float)

    def fit(self, X: pd.DataFrame, y=None):
        self.design_cols_ = [c for c in DESIGN_COLS if c in X.columns] if self.use_design else []
        self.metrics_, self.rho_ = [], {}
        if self.use_metrics:
            cols = [c for c in metric_columns(X) if not is_noise_metric(c)]
            if self.metric_kind == "rates":
                cols = [c for c in cols if RATE_RE.search(c)]
            M = self._numeric(X, cols)
            nan_frac = np.isnan(M).mean(0)
            nun = np.array([np.unique(col[~np.isnan(col)]).size for col in M.T])
            keep = (nan_frac <= self.max_nan_frac) & (nun >= 2)
            cands = [c for c, k in zip(cols, keep) if k]
            M = signed_log(M[:, keep])
            med = np.nanmedian(M, axis=0)
            M = np.where(np.isnan(M), med, M)
            self.medians_ = dict(zip(cands, med))
            chosen = list(range(len(cands)))
            if self.k is not None and y is not None and len(cands) > self.k:
                R = stats.rankdata(M, axis=0)
                R = R - R.mean(0)
                R /= np.linalg.norm(R, axis=0) + 1e-12
                yr = stats.rankdata(np.asarray(y, float))
                yr = (yr - yr.mean()) / (np.linalg.norm(yr - yr.mean()) + 1e-12)
                rho = R.T @ yr
                order = np.argsort(-np.abs(rho))
                chosen = []
                for j in order:
                    if len(chosen) >= self.k:
                        break
                    if self.dedupe and chosen:
                        if np.max(np.abs(R[:, chosen].T @ R[:, j])) >= self.dedupe:
                            continue
                    chosen.append(j)
                self.rho_ = {cands[j]: float(rho[j]) for j in chosen}
            self.metrics_ = [cands[j] for j in chosen]
        self.feature_names_ = self.design_cols_ + self.metrics_
        return self

    def transform(self, X: pd.DataFrame):
        parts = []
        if self.design_cols_:
            parts.append(np.nan_to_num(self._numeric(X, self.design_cols_), nan=0.0))
        if self.metrics_:
            M = signed_log(self._numeric(X, self.metrics_))
            med = np.array([self.medians_[c] for c in self.metrics_])
            parts.append(np.where(np.isnan(M), med, M))
        return np.hstack(parts) if parts else np.zeros((len(X), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


class Clipped(BaseEstimator, RegressorMixin):
    """Wraps a regressor and clips its predictions to the range of targets
    seen in training. Stops linear models from extrapolating to absurd
    speedups on kernels unlike anything in the training data."""

    def __init__(self, estimator, clip=True):
        self.estimator = estimator
        self.clip = clip

    def fit(self, X, y, sample_weight=None):
        self.estimator_ = clone(self.estimator)
        y = np.asarray(y, float)
        if sample_weight is not None and _accepts_weight(self.estimator_):
            self.estimator_.fit(X, y, sample_weight=sample_weight)
        else:
            self.estimator_.fit(X, y)
        self.lo_, self.hi_ = float(y.min()), float(y.max())
        return self

    def predict(self, X):
        p = np.ravel(self.estimator_.predict(X))
        return np.clip(p, self.lo_, self.hi_) if self.clip else p


def _accepts_weight(est) -> bool:
    import inspect
    try:
        return "sample_weight" in inspect.signature(est.fit).parameters
    except (TypeError, ValueError):
        return False


def make_pipeline(estimator, k=None, scale=True, use_metrics=True, use_design=True,
                  metric_kind="all", clip=True):
    steps = [("features", FeatureBuilder(k=k, use_metrics=use_metrics, use_design=use_design,
                                         metric_kind=metric_kind))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", Clipped(estimator, clip=clip)))
    return Pipeline(steps)


class AverageEnsemble(BaseEstimator, RegressorMixin):
    """Mean of several full pipelines (each with its own feature selection)."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y, sample_weight=None):
        self.members_ = [fit_model(clone(m), X, y, sample_weight) for m in self.members]
        return self

    def predict(self, X):
        return np.mean([np.ravel(m.predict(X)) for m in self.members_], axis=0)


def app_weights(apps) -> np.ndarray:
    """Weight rows so every application contributes the same total weight."""
    apps = pd.Series(np.asarray(apps))
    w = 1.0 / apps.map(apps.value_counts()).to_numpy(float)
    return w * len(w) / w.sum()


def fit_model(model, X, y, sample_weight=None):
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        return model.fit(X, y, model__sample_weight=sample_weight)
    return model.fit(X, y, sample_weight=sample_weight)


# --------------------------------------------------------------------------- #
# Model zoo
# --------------------------------------------------------------------------- #
def model_zoo(seed: int = 0, quick: bool = False) -> dict[str, Pipeline]:
    """Candidate models. Names read as '<model> | <features>'.

    features: design   = only the DSM design columns
              topK     = design columns + K baseline metrics most correlated
                         with the target (chosen inside each CV fold)
              all      = design columns + every usable baseline metric
              rates/all-metrics: 'rates' = only scale-free metrics
                         (utilisation %, per-cycle, ratios, launch config)
    """
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR

    def gp():
        kern = (ConstantKernel(1.0) * RBF(length_scale=3.0, length_scale_bounds=(1e-2, 1e3))
                + WhiteKernel(0.1, (1e-4, 1e1)))
        return GaussianProcessRegressor(kernel=kern, normalize_y=True, random_state=seed,
                                        n_restarts_optimizer=0 if quick else 2)

    n_trees = 200 if quick else 500
    zoo: dict[str, Pipeline] = {
        "mean (no model)": make_pipeline(DummyRegressor(), use_metrics=False,
                                         use_design=False, scale=False),
        "ridge | design only": make_pipeline(Ridge(alpha=1.0), use_metrics=False),
    }
    kinds = ("rates",) if quick else ("rates", "all")
    for kind in kinds:
        sfx = "" if kind == "all" else " rates"
        for k in ((10,) if quick else (5, 10, 20)):
            zoo[f"ridge a=10 | top{k}{sfx}"] = make_pipeline(Ridge(alpha=10.0), k=k,
                                                             metric_kind=kind)
        for k in ((10,) if quick else (5, 10, 15)):
            zoo[f"knn k=3 | top{k}{sfx}"] = make_pipeline(
                KNeighborsRegressor(n_neighbors=3, weights="distance"), k=k, metric_kind=kind)
        for k in ((10,) if quick else (10, 20)):
            for C in ((10,) if quick else (3, 10, 30)):
                zoo[f"svr C={C} | top{k}{sfx}"] = make_pipeline(
                    SVR(C=C, epsilon=0.05, gamma="scale"), k=k, metric_kind=kind)
        for k in ((40,) if quick else (20, 40)):
            zoo[f"gaussian process | top{k}{sfx}"] = make_pipeline(gp(), k=k, metric_kind=kind)
        if quick:
            continue
        zoo[f"pls 2 comp | top20{sfx}"] = make_pipeline(PLSRegression(n_components=2), k=20,
                                                        metric_kind=kind)
        zoo[f"mlp 32-16 | top20{sfx}"] = make_pipeline(
            MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, learning_rate_init=3e-3,
                         max_iter=5000, random_state=seed), k=20, metric_kind=kind)
        zoo[f"extra trees | all{sfx}"] = make_pipeline(
            ExtraTreesRegressor(n_estimators=n_trees, min_samples_leaf=2, max_features=0.33,
                                random_state=seed, n_jobs=1), metric_kind=kind, scale=False)
        zoo[f"random forest | all{sfx}"] = make_pipeline(
            RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=2, max_features=0.33,
                                  random_state=seed, n_jobs=1), metric_kind=kind, scale=False)
        try:
            from xgboost import XGBRegressor
            zoo[f"xgboost | all{sfx}"] = make_pipeline(
                XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=2, subsample=0.8,
                             colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0,
                             random_state=seed, n_jobs=1, verbosity=0),
                metric_kind=kind, scale=False)
        except Exception:  # not installed, or (macOS) libomp missing
            pass
    return zoo


def feature_builders(model) -> list:
    """All FeatureBuilder steps inside a fitted pipeline or ensemble."""
    if isinstance(model, Pipeline):
        return [model.named_steps["features"]]
    if hasattr(model, "members_"):
        return [b for m in model.members_ for b in feature_builders(m)]
    return []


def model_family(name: str) -> str:
    return name.split("|")[0].split()[0]


# --------------------------------------------------------------------------- #
# Cross-validation and scores
# --------------------------------------------------------------------------- #
CV_SCHEMES = {
    "app": "leave-one-APP-out (brand-new kernel)",
    "baseline": "leave-one-BASELINE-run-out (known kernel, new configuration)",
}


def _fold(model, X, y, tr, te, balance):
    import warnings
    warnings.filterwarnings("ignore")
    w = app_weights(X["app"].iloc[tr]) if balance else None
    m = fit_model(clone(model), X.iloc[tr], y[tr], w)
    return te, np.ravel(m.predict(X.iloc[te]))


def cv_predict(model, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
               balance: bool = False, n_jobs: int = 1) -> np.ndarray:
    """Out-of-fold predictions, holding out one group at a time."""
    from joblib import Parallel, delayed
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    out = Parallel(n_jobs=n_jobs)(delayed(_fold)(model, X, y, tr, te, balance)
                                  for tr, te in splits)
    pred = np.full(len(y), np.nan)
    for te, p in out:
        pred[te] = p
    return pred


def scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """y and pred are log2(speedup)."""
    err = pred - y
    abs_err = np.abs(err)
    sp, sp_hat = 2.0 ** y, 2.0 ** pred
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    rho = stats.spearmanr(y, pred)[0] if np.std(pred) > 0 else np.nan
    return {
        "R2_log2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "MAE_log2": float(abs_err.mean()),
        "RMSE_log2": float(np.sqrt((err ** 2).mean())),
        "typical_factor_error": float(2 ** np.median(abs_err)),   # x off, median case
        "median_abs_pct_err": float(np.median(np.abs(sp_hat - sp) / sp) * 100),
        "spearman_rank": float(rho),
        "direction_acc": float(np.mean((y > 0) == (pred > 0))),
        # mean of "slower correctly called" and "faster correctly called"
        "balanced_direction_acc": balanced_direction(y, pred),
        "within_25pct": float(np.mean(abs_err <= np.log2(1.25))),
        "within_2x": float(np.mean(abs_err <= 1.0)),
    }


def balanced_direction(y: np.ndarray, pred: np.ndarray) -> float:
    rec = [np.mean((pred[y > 0]) > 0) if (y > 0).any() else np.nan,
           np.mean((pred[y <= 0]) <= 0) if (y <= 0).any() else np.nan]
    return float(np.nanmean(rec))
