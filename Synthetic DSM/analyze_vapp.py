#!/usr/bin/env python3
"""Analyse the virtual-app sweep: correlations on both kernels, fidelity of the
presets against your real apps, and train-on-synthetic / test-on-real.

Needs pandas and numpy (the dsm_speedup_model venv has them); `transfer` uses
scikit-learn when it is installed and a plain k-nearest-neighbour model when not.

  PY="../Application Codes/dsm_speedup_model/.venv/bin/python"
  $PY analyze_vapp.py correlate     # vapp_correlations.csv
  $PY analyze_vapp.py fidelity      # fidelity_report.csv: presets vs the real kernels
  $PY analyze_vapp.py transfer      # transfer_report.csv: trained on virtual apps, tested on real pairs

Inputs (defaults)
  --vapp  NCU_vapp_sweep/vapp_pairs.csv                       (profile_vapp_sweep.py)
  --real  ../Filtered Test 1/NCU_filtered_sweep/pairs_dataset.csv  (profile_filtered_sweep.py)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vapp_gen  # noqa: E402

DEFAULT_VAPP = HERE / "NCU_vapp_sweep" / "vapp_pairs.csv"
DEFAULT_REAL = HERE.parent / "Filtered Test 1" / "NCU_filtered_sweep" / "pairs_dataset.csv"
DEFAULT_METRICS = HERE.parent / "Filtered Test 1" / "metrics_100.csv"


def metric_names(vapp: pd.DataFrame) -> list:
    return [c[len("base__"):] for c in vapp.columns if c.startswith("base__")]


def slog(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    return np.sign(x) * np.log10(1 + x.abs())


def spearman(x: pd.Series, y: pd.Series):
    ok = x.notna() & y.notna()
    if ok.sum() < 5 or x[ok].nunique() < 3:
        return float("nan"), int(ok.sum())
    return float(x[ok].rank().corr(y[ok].rank())), int(ok.sum())


def load_vapp(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df = df[(df["valid"] == 1) & df["log2_speedup"].notna()].copy()
    return df


# --------------------------------------------------------------------------- #
def cmd_correlate(a: argparse.Namespace) -> None:
    v = load_vapp(a.vapp)
    if not a.include_cluster1:
        v = v[v["cluster_size"] > 1]
    y = v["log2_speedup"]
    rows = []
    for m in metric_names(v):
        b = pd.to_numeric(v[f"base__{m}"], errors="coerce")
        d = pd.to_numeric(v[f"dsm__{m}"], errors="coerce")
        ratio = slog(d) - slog(b)  # how the DSM version changed the metric
        row = {"metric": m}
        for name, x in (("base", b), ("dsm", d), ("dsm_vs_base", ratio)):
            r, n = spearman(x, y)
            row[f"rho_{name}"] = r
            row[f"n_{name}"] = n
        for pat, g in v.groupby("pattern"):
            row[f"rho_base[{pat}]"] = spearman(pd.to_numeric(g[f"base__{m}"], errors="coerce"),
                                                g["log2_speedup"])[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    out["abs_rho_base"] = out["rho_base"].abs()
    out = out.sort_values("abs_rho_base", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    path = a.vapp.parent / "vapp_correlations.csv"
    out.to_csv(path, index=False)
    print(f"{len(v)} virtual-app pairs, {int((v['speedup'] > 1).sum())} with DSM faster")
    print(v.groupby("pattern")["speedup"].describe()[["count", "50%", "max"]].to_string())
    print("\nTop 20 baseline metrics by |Spearman rho| with log2 speedup:")
    print(out.head(20)[["rank", "metric", "rho_base", "rho_dsm", "rho_dsm_vs_base"]]
          .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print(f"\nwrote {path}")


# --------------------------------------------------------------------------- #
def cmd_fidelity(a: argparse.Namespace) -> None:
    v = pd.read_csv(a.vapp, low_memory=False)
    real = pd.read_csv(a.real, low_memory=False)
    metrics = [m for m in metric_names(v) if m in real.columns]
    # one row per distinct real baseline run
    rb = real.drop_duplicates(["base_tag", "base_kernel"]).copy()
    rb["kernel_id"] = rb["base_variant"] + ":" + rb["base_kernel"]
    Xr = pd.DataFrame({m: slog(rb[m]) for m in metrics})
    mu, sd = Xr.mean(), Xr.std().replace(0, np.nan)
    Zr = (Xr - mu) / sd
    usable = [m for m in metrics if Zr[m].notna().sum() > 3 and np.isfinite(sd[m])]
    Zr = Zr[usable].fillna(0)
    centroids = Zr.groupby(rb["kernel_id"].values).median()

    vb = v[v["source"] == "preset"].drop_duplicates("vapp")
    rows = []
    for _, s in vb.iterrows():
        pr = vapp_gen.PRESETS.get(s["preset"], {})
        z = ((pd.Series({m: slog(pd.Series([s[f"base__{m}"]]))[0] for m in usable}) - mu[usable])
             / sd[usable]).fillna(0)
        dist = ((centroids - z) ** 2).mean(axis=1).pow(0.5).sort_values()
        target = ":".join(pr["real"]) if pr.get("real") else ""
        row = {"preset": s["preset"], "pattern": s["pattern"], "mimics": s["mimics"],
               "target_real_kernel": target, "nearest_real_kernel": dist.index[0],
               "nearest_distance": round(float(dist.iloc[0]), 3)}
        if target and target in centroids.index:
            c = centroids.loc[target]
            row["distance_to_target"] = round(float(dist[target]), 3)
            row["rank_of_target"] = int(list(dist.index).index(target)) + 1
            row["profile_corr_with_target"] = round(float(np.corrcoef(z, c)[0, 1]), 3)
            within = Zr[rb["kernel_id"].values == target]
            row["metrics_inside_real_range"] = round(float(
                ((z >= within.min() - 0.25) & (z <= within.max() + 0.25)).mean()), 3)
            # speedups at the same cluster sizes
            fam = real[(real["base_variant"] + ":" + real["base_kernel"] == target) & (real["valid"] == 1)]
            sv = v[(v["vapp"] == s["vapp"]) & (v["valid"] == 1)]
            for c_ in sorted(set(sv["cluster_size"])):
                rs = fam[fam["cluster_size"] == c_]["speedup"]
                ss = sv[sv["cluster_size"] == c_]["speedup"]
                row[f"speedup_c{c_}_virtual"] = round(float(ss.median()), 3) if len(ss) else ""
                row[f"speedup_c{c_}_real_median"] = round(float(rs.median()), 3) if len(rs) else ""
        rows.append(row)
    out = pd.DataFrame(rows)
    path = a.vapp.parent / "fidelity_report.csv"
    out.to_csv(path, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 40):
        cols = [c for c in ["preset", "target_real_kernel", "nearest_real_kernel", "rank_of_target",
                            "profile_corr_with_target", "metrics_inside_real_range"] if c in out]
        print(out[out["target_real_kernel"] != ""][cols].to_string(index=False))
    print(f"\n{len(usable)} metrics compared (z-scores over the {len(rb)} real baseline runs)")
    print(f"wrote {path}")


# --------------------------------------------------------------------------- #
def features(df: pd.DataFrame, metrics: list, prefix: str) -> pd.DataFrame:
    X = pd.DataFrame({m: slog(df[prefix + m]) for m in metrics})
    X["log2_cluster"] = np.log2(pd.to_numeric(df["cluster_size"], errors="coerce"))
    for k in ("dsm_remote_read", "dsm_remote_write", "dsm_remote_atomic"):
        X[k] = pd.to_numeric(df.get(k, 0), errors="coerce").fillna(0)
    return X


def cmd_transfer(a: argparse.Namespace) -> None:
    v = load_vapp(a.vapp)
    v = v[v["cluster_size"] > 1]
    real = pd.read_csv(a.real, low_memory=False)
    real = real[(real["use_for_correlation"] == 1) & real["log2_speedup"].notna()].copy()
    metrics = [m for m in metric_names(v) if m in real.columns]
    Xs, ys = features(v, metrics, "base__"), v["log2_speedup"].values
    Xr, yr = features(real, metrics, ""), real["log2_speedup"].values
    keep = [c for c in Xs.columns if Xs[c].notna().mean() > 0.8 and Xs[c].nunique() > 1]
    med = Xs[keep].median()
    Xs, Xr = Xs[keep].fillna(med), Xr[keep].fillna(med)
    try:
        from sklearn.ensemble import ExtraTreesRegressor
        model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=0)
        model.fit(Xs.values, ys)
        pred = model.predict(Xr.values)
        name = "ExtraTrees (scikit-learn)"
    except ImportError:
        mu, sd = Xs.mean(), Xs.std().replace(0, 1)
        A, B = ((Xs - mu) / sd).values, ((Xr - mu) / sd).values
        d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
        nn = np.argsort(d, axis=1)[:, :15]
        pred = ys[nn].mean(axis=1)
        name = "15-nearest neighbours (no scikit-learn)"
    real["pred_log2_speedup"] = pred
    rows = []
    for fam, g in [("ALL", real)] + list(real.groupby("family")):
        rho = spearman(pd.Series(g["pred_log2_speedup"].values), pd.Series(g["log2_speedup"].values))[0]
        rows.append({"family": fam, "n": len(g), "spearman": rho,
                     "sign_accuracy": float(((g["pred_log2_speedup"] > 0) == (g["log2_speedup"] > 0)).mean()),
                     "mae_log2": float((g["pred_log2_speedup"] - g["log2_speedup"]).abs().mean())})
    out = pd.DataFrame(rows)
    path = a.vapp.parent / "transfer_report.csv"
    out.to_csv(path, index=False)
    real[["family", "config", "cluster_size", "speedup", "log2_speedup", "pred_log2_speedup"]].to_csv(
        a.vapp.parent / "transfer_predictions.csv", index=False)
    print(f"model: {name}; trained on {len(Xs)} virtual-app pairs, tested on {len(Xr)} real pairs, "
          f"{len(keep)} features")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nwrote {path} and transfer_predictions.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("correlate", "fidelity", "transfer"))
    ap.add_argument("--vapp", type=Path, default=DEFAULT_VAPP)
    ap.add_argument("--real", type=Path, default=DEFAULT_REAL)
    ap.add_argument("--include-cluster1", action="store_true")
    a = ap.parse_args()
    {"correlate": cmd_correlate, "fidelity": cmd_fidelity, "transfer": cmd_transfer}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
