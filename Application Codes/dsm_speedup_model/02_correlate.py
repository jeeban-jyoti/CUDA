#!/usr/bin/env python3
"""Step 2 - which BASELINE ncu metrics tell you how much a DSM version gains?

Target: log2(speedup), speedup = baseline time / DSM time
        (> 0 means the DSM version is faster, < 0 means slower).

Three views of every metric, because the pairs are not independent:

  pooled          Spearman over all usable pairs. Easy to read, but a metric
                  can score high just because it tells the apps apart.
  baseline-level  Each distinct baseline run counted once (its pairs'
                  log2 speedups averaged). Honest sample size and p-values.
  design-adjusted Speedup minus the mean of its (DSM family, cluster size)
                  group, correlated with the metric. Asks "for the same DSM
                  design, do kernels with a higher value of this metric gain
                  more?" - the best hint of a real, transferable signal.

Plus sign consistency across DSM families, BH-FDR q-values, mutual
information, and redundancy groups (metrics that move together with
|rho| >= --redundancy are folded under their strongest member).

Outputs (in --out-dir):
  correlations_all.csv     every metric, all statistics
  top_metrics.csv          de-duplicated ranking (one row per redundancy group)
  plots/top_metrics_bar.png, plots/top_metrics_scatter.png
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (DEFAULT_OUT_DIR, TARGET, bh_fdr, metric_group, model_frame,
                    read_pairs, signed_log, usable_metrics)

warnings.filterwarnings("ignore", category=getattr(stats, "ConstantInputWarning", RuntimeWarning))


def spearman(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 5 or np.unique(x[m]).size < 3:
        return np.nan, np.nan
    r, p = stats.spearmanr(x[m], y[m])
    return float(r), float(p)


def pearson(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 5 or np.std(x[m]) == 0:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def analyse(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    y = df[TARGET].to_numpy(float)

    # baseline-level: one row per distinct baseline run
    base = df.groupby("base_tag").agg({TARGET: "mean", **{m: "first" for m in metrics}})
    yb = base[TARGET].to_numpy(float)

    # design-adjusted target: remove the (family, cluster size) mean
    grp = df["family"] + "|c" + df["cluster_size"].astype(str)
    group_sizes = grp.map(grp.value_counts())
    y_adj = (df[TARGET] - df.groupby(grp)[TARGET].transform("mean")).to_numpy(float)
    adj_mask = (group_sizes >= 3).to_numpy()   # singleton groups carry no information

    families = [f for f, g in df.groupby("family") if g["base_tag"].nunique() >= 4]

    rows = []
    for m in metrics:
        x = pd.to_numeric(df[m], errors="coerce").to_numpy(float)
        xb = pd.to_numeric(base[m], errors="coerce").to_numpy(float)
        r_pool, p_pool = spearman(x, y)
        r_base, p_base = spearman(xb, yb)
        r_adj, p_adj = spearman(x[adj_mask], y_adj[adj_mask])
        fam_r = []
        for f in families:
            sel = (df["family"] == f).to_numpy()
            r, _ = spearman(x[sel], y[sel])
            if not np.isnan(r):
                fam_r.append(r)
        ref = r_adj if not np.isnan(r_adj) else r_pool
        consistency = (np.mean([np.sign(r) == np.sign(ref) for r in fam_r])
                       if fam_r and not np.isnan(ref) else np.nan)
        rows.append({
            "metric": m, "group": metric_group(m),
            "n_pairs": int((~np.isnan(x)).sum()), "n_baselines": int((~np.isnan(xb)).sum()),
            "spearman_pooled": r_pool, "p_pooled": p_pool,
            "spearman_baseline_level": r_base, "p_baseline_level": p_base,
            "spearman_design_adjusted": r_adj, "p_design_adjusted": p_adj,
            "pearson_pooled_logx": pearson(signed_log(x), y),
            "families_tested": len(fam_r),
            "mean_within_family_rho": float(np.mean(fam_r)) if fam_r else np.nan,
            "sign_consistency": consistency,
            "baseline_min": np.nanmin(x), "baseline_median": np.nanmedian(x),
            "baseline_max": np.nanmax(x),
        })
    res = pd.DataFrame(rows)
    for col in ["pooled", "baseline_level", "design_adjusted"]:
        res[f"q_{col}"] = bh_fdr(res[f"p_{col}"].to_numpy())

    # Mutual information (non-linear dependence), on log-compressed values
    try:
        from sklearn.feature_selection import mutual_info_regression
        X = signed_log(df[metrics].apply(pd.to_numeric, errors="coerce"))
        X = X.fillna(X.median())
        res["mutual_info"] = mutual_info_regression(X.to_numpy(), y, random_state=0,
                                                    n_neighbors=min(5, len(y) - 1))
    except Exception as e:  # pragma: no cover
        print(f"  (mutual information skipped: {e})")
        res["mutual_info"] = np.nan

    # Composite score: strength that survives all three views, scaled by consistency
    strength = res[["spearman_pooled", "spearman_baseline_level",
                    "spearman_design_adjusted"]].abs()
    res["score"] = (strength.fillna(0).mean(axis=1)
                    * res["sign_consistency"].fillna(0.5).clip(lower=0.25))
    res["direction"] = np.where(res["spearman_design_adjusted"].fillna(res["spearman_pooled"]) > 0,
                                "higher -> bigger DSM gain", "higher -> smaller DSM gain")
    return res.sort_values("score", ascending=False).reset_index(drop=True)


def deduplicate(df: pd.DataFrame, res: pd.DataFrame, threshold: float, top: int) -> pd.DataFrame:
    """Greedy: walk the ranking, fold any metric that is |rho|>=threshold with
    an already-kept one into that one's group."""
    X = df[res["metric"]].apply(pd.to_numeric, errors="coerce").rank()
    kept, members = [], {}
    for m in res["metric"]:
        if len(kept) >= top:
            break
        col = X[m]
        twin = None
        for k in kept:
            r = col.corr(X[k])
            if pd.notna(r) and abs(r) >= threshold:
                twin = k
                break
        if twin is None:
            kept.append(m)
            members[m] = []
        else:
            members[twin].append(m)
    out = res.set_index("metric").loc[kept].reset_index()
    out.insert(1, "redundant_metrics", [len(members[m]) for m in kept])
    out["redundant_examples"] = [" | ".join(members[m][:4]) for m in kept]
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def plots(df: pd.DataFrame, top: pd.DataFrame, out_dir: Path, n_bar: int = 25) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not installed - skipping plots")
        return
    pdir = out_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)

    t = top.head(n_bar).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(t) + 1.5))
    yy = np.arange(len(t))
    ax.barh(yy - 0.27, t["spearman_pooled"], 0.27, label="pooled", color="#9aa5b1")
    ax.barh(yy, t["spearman_baseline_level"], 0.27, label="baseline-level", color="#4c78a8")
    ax.barh(yy + 0.27, t["spearman_design_adjusted"], 0.27, label="design-adjusted",
            color="#e45756")
    ax.set_yticks(yy, [m if len(m) < 70 else m[:67] + "..." for m in t["metric"]], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Spearman rho with log2(DSM speedup)")
    ax.set_title("Top baseline metrics vs DSM speedup (de-duplicated)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(pdir / "top_metrics_bar.png", dpi=150)
    plt.close(fig)

    show = top.head(9)["metric"].tolist()
    apps = sorted(df["app"].unique())
    colors = dict(zip(apps, ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]))
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))
    for ax, m in zip(axes.flat, show):
        x = pd.to_numeric(df[m], errors="coerce")
        for a in apps:
            s = df["app"] == a
            ax.scatter(x[s], df.loc[s, "speedup"], s=18, alpha=0.8, color=colors[a], label=a)
        ax.set_yscale("log", base=2)
        if (x > 0).all() and x.max() / max(x.min(), 1e-12) > 100:
            ax.set_xscale("log")
        ax.axhline(1, color="k", lw=0.6, ls="--")
        ax.set_title(m if len(m) < 55 else m[:52] + "...", fontsize=8)
        ax.set_ylabel("speedup (log2)", fontsize=8)
    axes.flat[0].legend(fontsize=7)
    for ax in axes.flat[len(show):]:
        ax.axis("off")
    fig.suptitle("Top metrics of the baseline kernel vs DSM speedup (dashed = no change)")
    fig.tight_layout()
    fig.savefig(pdir / "top_metrics_scatter.png", dpi=150)
    plt.close(fig)
    print(f"  plots -> {pdir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--include-cluster1", action="store_true",
                    help="also use pairs whose DSM run had cluster size 1")
    ap.add_argument("--redundancy", type=float, default=0.95,
                    help="|rho| at which two metrics count as the same signal (default 0.95)")
    ap.add_argument("--top", type=int, default=40, help="rows in top_metrics.csv")
    args = ap.parse_args()

    df = model_frame(read_pairs(args.out_dir), args.include_cluster1)
    metrics = usable_metrics(df)
    print(f"{len(df)} pairs, {df['base_tag'].nunique()} distinct baselines, "
          f"{len(metrics)} usable baseline metrics")

    res = analyse(df, metrics)
    res.to_csv(args.out_dir / "correlations_all.csv", index=False)
    top = deduplicate(df, res, args.redundancy, args.top)
    top.to_csv(args.out_dir / "top_metrics.csv", index=False)
    plots(df, top, args.out_dir)

    sig = (res["q_baseline_level"] < 0.10).sum()
    print(f"\nmetrics with baseline-level FDR q < 0.10: {sig} of {len(res)}")
    show = top.head(20)[["rank", "metric", "group", "spearman_pooled",
                         "spearman_baseline_level", "spearman_design_adjusted",
                         "sign_consistency", "q_baseline_level", "redundant_metrics"]]
    with pd.option_context("display.width", 220, "display.max_colwidth", 70):
        print("\nTop 20 (de-duplicated):")
        print(show.round(3).to_string(index=False))
    print(f"\nwrote {args.out_dir / 'correlations_all.csv'}")
    print(f"wrote {args.out_dir / 'top_metrics.csv'}")


if __name__ == "__main__":
    main()
