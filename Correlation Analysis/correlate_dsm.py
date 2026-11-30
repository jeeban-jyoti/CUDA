#!/usr/bin/env python3
"""Correlate the 100 ncu metrics with the DSM speedup on three datasets:

  real      the 32 real apps         (real_apps/NCU_real_sweep/real_pairs.csv)
  vapp      the virtual apps         (Synthetic DSM/NCU_vapp_sweep/vapp_pairs.csv)
  combined  both together, metrics aligned by name

Both pair files have one row per (baseline, DSM) pair with `speedup`,
`log2_speedup`, `valid`, the statuses, and the 100 metrics of each kernel as
base__<metric> and dsm__<metric>.

Which pairs are used
  * valid == 1, base and DSM status OK (and timing status OK for real apps),
    speedup a finite number > 0.  Everything else (FAIL, WRONG, TIMEOUT,
    DSM_SKIPPED, NO_FIT, INVALID, CUDA_ERROR, NOT_PROFILED, ...) is dropped and
    counted in exclusions.csv.
  * cluster size > 1 (a cluster of 1 has no DSM traffic); --include-cluster1
    keeps them.
  * a metric value that is empty, NaN or inf is missing for that pair only.

What is correlated (y = log2 speedup; > 0 means the DSM kernel is faster)
  rho_base         Spearman of the BASELINE metric with y: the predictor you
                   want, because it is measurable before writing the DSM kernel
  pearson_base     Pearson of slog(metric) with y, slog(x) = sign(x)*log10(1+|x|)
  p_base, q_base   p-value of rho_base and its Benjamini-Hochberg q-value
  rho_dsm          Spearman of the DSM kernel's metric with y
  rho_dsm_vs_base  Spearman of slog(dsm) - slog(base) with y (how DSM changed it)
  group_sign_agree share of the apps (real) / patterns (vapp) with >= --min-group
                   pairs whose own rho_base has the same sign as the overall one
  research_agrees  sign of rho_base matches expected_by_research in metrics_100.csv
Combined only, because ~1000 vapp pairs would otherwise drown ~150 real pairs:
  rho_base_within    Spearman after ranking x and y inside each source (removes
                     a shift between real and virtual apps)
  rho_base_balanced  rank correlation with each source given equal total weight
  rho_base_real, rho_base_vapp, sources_agree   the two sources on their own

Run (from this folder, with the venv that has pandas and numpy):
  PY="../Application Codes/dsm_speedup_model/.venv/bin/python"
  $PY correlate_dsm.py                       # all three datasets
  $PY correlate_dsm.py --datasets real       # one dataset
  $PY correlate_dsm.py --sort pearson --top 30
  $PY correlate_dsm.py --clusters 2 4        # only these cluster sizes
  $PY correlate_dsm.py --exclude-apps bfs spmv --vapp-sources preset jitter

Writes into --out-dir (default ./out):
  correlations_real.csv, correlations_vapp.csv, correlations_combined.csv
  top_metrics_comparison.csv   rank and rho of every metric in each dataset
  pairs_used_<dataset>.csv     the pairs actually used (aligned columns)
  exclusions.csv               why each dropped pair was dropped
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def first_existing(*cands: Path) -> Path:
    for c in cands:
        if c.exists():
            return c
    return cands[0]


DEFAULT_REAL = first_existing(ROOT / "real_apps" / "NCU_real_sweep" / "real_pairs.csv",
                              ROOT / "Real Apps" / "NCU_real_sweep" / "real_pairs.csv")
DEFAULT_VAPP = first_existing(ROOT / "Synthetic DSM" / "NCU_vapp_sweep" / "vapp_pairs.csv",
                              ROOT / "synthetic_dsm" / "NCU_vapp_sweep" / "vapp_pairs.csv")
DEFAULT_METRICS = first_existing(ROOT / "Filtered Test 1" / "metrics_100.csv",
                                 ROOT / "filtered_test_1" / "metrics_100.csv")
OK = "OK"


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def num(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    return x.where(np.isfinite(x))


def slog(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log10(1 + x.abs())


def load(path: Path, source: str, a: argparse.Namespace):
    """Read one pair file -> (used pairs in a common layout, exclusions)."""
    df = pd.read_csv(path, low_memory=False, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    n0 = len(df)
    if source == "real":
        group = df.get("app", pd.Series("", index=df.index))
        cluster = num(df.get("cluster", pd.Series(index=df.index, dtype=str)))
        ident = df.get("pair_id", pd.Series(df.index.astype(str), index=df.index)).astype(str)
        config = group + " " + df.get("knobs", "")
    else:
        group = df.get("pattern", pd.Series("", index=df.index))
        cluster = num(df.get("cluster_size", pd.Series(index=df.index, dtype=str)))
        ident = df.get("config", pd.Series(df.index.astype(str), index=df.index)).astype(str)
        config = df.get("vapp", "") + " " + df.get("preset", "")

    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask, why):
        mask = mask & (reason == "")
        reason[mask] = why

    st = lambda c: df[c].str.strip().str.upper() if c in df else pd.Series("", index=df.index)
    bst, dst = st("base_status"), st("dsm_status")
    tst = st("timing_status")
    # statuses first, so the reason says WHY a pair is invalid
    mark(dst != OK, "dsm_status=" + dst.replace("", "MISSING"))
    mark(bst != OK, "base_status=" + bst.replace("", "MISSING"))
    if source == "real":
        mark((tst != "") & (tst != OK), "timing_status=" + tst)
    sp = num(df.get("speedup", pd.Series(index=df.index, dtype=str)))
    mark(sp.isna() | (sp <= 0), pd.Series("speedup missing or <= 0", index=df.index))
    valid = num(df.get("valid", pd.Series("1", index=df.index)))
    mark(valid != 1, pd.Series("valid != 1", index=df.index))
    mark(cluster.isna(), pd.Series("cluster size missing", index=df.index))
    if not a.include_cluster1:
        mark(cluster <= 1, pd.Series("cluster size 1", index=df.index))
    if a.clusters:
        mark(~cluster.isin(a.clusters), pd.Series("cluster not in --clusters", index=df.index))
    if source == "real":
        if a.apps:
            mark(~group.isin(a.apps), pd.Series("app not in --apps", index=df.index))
        if a.exclude_apps:
            mark(group.isin(a.exclude_apps), pd.Series("app in --exclude-apps", index=df.index))
    else:
        if a.patterns:
            mark(~group.isin(a.patterns), pd.Series("pattern not in --patterns", index=df.index))
        if a.vapp_sources and "source" in df:
            mark(~df["source"].isin(a.vapp_sources), pd.Series("source not in --vapp-sources", index=df.index))

    excl = pd.DataFrame({"dataset": source, "id": ident, "group": group, "cluster_size": cluster,
                         "base_status": bst, "dsm_status": dst, "reason": reason})[reason != ""]

    keep = reason == ""
    metrics = [c[len("base__"):] for c in df.columns if c.startswith("base__")]
    out = pd.DataFrame({"source": source, "id": ident[keep], "group": group[keep],
                        "config": config[keep].str.strip(), "cluster_size": cluster[keep],
                        "speedup": sp[keep]})
    out["log2_speedup"] = np.log2(out["speedup"])
    cols = {}
    for m in metrics:
        cols[f"base__{m}"] = num(df.loc[keep, f"base__{m}"])
        dcol = f"dsm__{m}"
        cols[dcol] = num(df.loc[keep, dcol]) if dcol in df else pd.Series(np.nan, index=out.index)
    out = pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1).reset_index(drop=True)

    print(f"[{source}] {path}")
    print(f"  {n0} pairs in file, {len(out)} used, {n0 - len(out)} dropped")
    if len(excl):
        for why, n in excl["reason"].value_counts().items():
            print(f"    {n:>5}  {why}")
    if len(out):
        y = out["speedup"]
        print(f"  speedup of used pairs: min {y.min():.3f}  median {y.median():.3f}  "
              f"max {y.max():.3f}; DSM faster in {int((y > 1).sum())} of {len(y)}")
        print(f"  {out['group'].nunique()} {'apps' if source == 'real' else 'patterns'}, "
              f"cluster sizes {sorted(int(c) for c in out['cluster_size'].unique())}")
    return out, metrics, excl


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x)
    w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    vx, vy = (w * (x - mx) ** 2).sum(), (w * (y - my) ** 2).sum()
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float((w * (x - mx) * (y - my)).sum() / math.sqrt(vx * vy))


def corr_pair(x: pd.Series, y: pd.Series, min_n: int, kind: str = "spearman"):
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < min_n or x[ok].nunique() < 2:
        return float("nan"), n
    xs, ys = x[ok], y[ok]
    if kind == "spearman":
        xs, ys = xs.rank(), ys.rank()
    else:
        xs = slog(xs)
    return pearson(xs.values.astype(float), ys.values.astype(float)), n


def p_value(r: float, n: int) -> float:
    """Two-sided p of a correlation (t-test; scipy if present, else normal approx)."""
    if not np.isfinite(r) or n < 4:
        return float("nan")
    r = max(min(r, 0.999999), -0.999999)
    t = r * math.sqrt((n - 2) / (1 - r * r))
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), n - 2))
    except ImportError:
        return float(math.erfc(abs(t) / math.sqrt(2)))


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values (NaN stays NaN)."""
    q = pd.Series(np.nan, index=p.index)
    ok = p.dropna().sort_values()
    m = len(ok)
    if m == 0:
        return q
    vals = ok.values * m / np.arange(1, m + 1)
    vals = np.minimum.accumulate(vals[::-1])[::-1]
    q[ok.index] = np.minimum(vals, 1.0)
    return q


def within_rank(s: pd.Series, by: pd.Series) -> pd.Series:
    """Percentile rank inside each group (NaN stays NaN)."""
    return s.groupby(by).rank(pct=True)


def correlate(pairs: pd.DataFrame, metrics: list, info: pd.DataFrame, a: argparse.Namespace,
              combined: bool) -> pd.DataFrame:
    y = pairs["log2_speedup"]
    rows = []
    for m in metrics:
        b, d = pairs[f"base__{m}"], pairs[f"dsm__{m}"]
        row = {"metric": m}
        r, n = corr_pair(b, y, a.min_pairs)
        row.update(rho_base=r, pearson_base=corr_pair(b, y, a.min_pairs, "pearson")[0],
                   p_base=p_value(r, n), n_base=n,
                   n_distinct_base=int(b.nunique()))
        row["rho_dsm"], row["n_dsm"] = corr_pair(d, y, a.min_pairs)
        row["rho_dsm_vs_base"] = corr_pair(slog(d) - slog(b), y, a.min_pairs)[0]

        # does the sign hold inside each app / pattern?
        signs = []
        for _, g in pairs.groupby(["source", "group"] if combined else "group"):
            if len(g) >= a.min_group:
                rg, _ = corr_pair(g[f"base__{m}"], g["log2_speedup"], a.min_group)
                if np.isfinite(rg) and rg != 0:
                    signs.append(np.sign(rg))
        row["n_groups"] = len(signs)
        row["group_sign_agree"] = (float(np.mean([s == np.sign(r) for s in signs]))
                                   if signs and np.isfinite(r) else float("nan"))

        if combined:
            ok = b.notna() & y.notna()
            src = pairs["source"]
            per = {}
            for s in ("real", "vapp"):
                sel = src == s
                per[s] = corr_pair(b[sel], y[sel], a.min_pairs)
                row[f"rho_base_{s}"], row[f"n_{s}"] = per[s]
            if ok.sum() >= a.min_pairs and b[ok].nunique() > 1:
                xr, yr = within_rank(b[ok], src[ok]), within_rank(y[ok], src[ok])
                row["rho_base_within"] = pearson(xr.values, yr.values)
                cnt = src[ok].map(src[ok].value_counts())
                row["rho_base_balanced"] = pearson(b[ok].rank().values, y[ok].rank().values,
                                                   (1.0 / cnt).values)
            else:
                row["rho_base_within"] = row["rho_base_balanced"] = float("nan")
            rr, rv = per["real"][0], per["vapp"][0]
            row["sources_agree"] = ("" if not (np.isfinite(rr) and np.isfinite(rv))
                                    else "yes" if np.sign(rr) == np.sign(rv) else "NO")
        rows.append(row)

    out = pd.DataFrame(rows)
    out["q_base"] = bh(out["p_base"])
    if info is not None:
        out = info.merge(out, on="metric", how="right")
        exp = out["expected_by_research"].fillna("").str.lower()
        want = np.where(exp.str.contains("more gain"), 1, np.where(exp.str.contains("less gain"), -1, 0))
        sgn = np.sign(out["rho_base"])
        out["research_agrees"] = np.where(want == 0, "", np.where(sgn.isna(), "",
                                          np.where(sgn == want, "yes", "NO")))
    key = {"spearman": "rho_base", "pearson": "pearson_base",
           "within": "rho_base_within", "balanced": "rho_base_balanced"}[a.sort]
    if key not in out:
        key = "rho_base"
    out["abs_sort"] = out[key].abs()
    out = out.sort_values("abs_sort", ascending=False, na_position="last").drop(columns="abs_sort")
    out.insert(0, "rank", range(1, len(out) + 1))
    out.attrs["sort_key"] = key
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
def show(name: str, corr: pd.DataFrame, top: int) -> None:
    key = corr.attrs.get("sort_key", "rho_base")
    cols = ["rank", "metric"] + (["group"] if "group" in corr else []) + \
        [c for c in [key, "rho_base", "pearson_base", "q_base", "rho_base_real", "rho_base_vapp",
                     "rho_dsm_vs_base", "group_sign_agree", "research_agrees", "n_base"]
         if c in corr]
    cols = list(dict.fromkeys(cols))
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 60):
        print(f"\n=== {name}: top {top} metrics by |{key}| ===")
        fmt = {c: (lambda v: f"{v:.3g}") if c.startswith(("q_", "p_")) else
               (lambda v: f"{v:.2f}") if c == "group_sign_agree" else (lambda v: f"{v:+.3f}")
               for c in cols if corr[c].dtype.kind == "f"}
        print(corr.head(top)[cols].to_string(index=False, formatters=fmt))
    nan = int(corr["rho_base"].isna().sum())
    if nan:
        print(f"  ({nan} metrics have no rho: constant, missing, or fewer than the minimum pairs)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", type=Path, default=DEFAULT_REAL, help="real_pairs.csv")
    ap.add_argument("--vapp", type=Path, default=DEFAULT_VAPP, help="vapp_pairs.csv")
    ap.add_argument("--metrics", type=Path, default=DEFAULT_METRICS,
                    help="metrics_100.csv (group names and expected sign; optional)")
    ap.add_argument("--datasets", nargs="+", choices=["real", "vapp", "combined"],
                    default=["real", "vapp", "combined"])
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--sort", choices=["spearman", "pearson", "within", "balanced"], default="spearman",
                    help="rank metrics by this (within/balanced only apply to combined)")
    ap.add_argument("--top", type=int, default=20, help="rows to print per dataset")
    ap.add_argument("--min-pairs", type=int, default=10, help="minimum pairs for a correlation")
    ap.add_argument("--min-group", type=int, default=6, help="minimum pairs for a per-app/pattern rho")
    ap.add_argument("--include-cluster1", action="store_true")
    ap.add_argument("--clusters", type=float, nargs="+", help="only these cluster sizes")
    ap.add_argument("--apps", nargs="+", help="real apps to keep")
    ap.add_argument("--exclude-apps", nargs="+", help="real apps to drop")
    ap.add_argument("--patterns", nargs="+", help="vapp patterns to keep")
    ap.add_argument("--vapp-sources", nargs="+", help="vapp sources to keep: preset jitter lhs")
    a = ap.parse_args()

    need_real = "real" in a.datasets or "combined" in a.datasets
    need_vapp = "vapp" in a.datasets or "combined" in a.datasets
    data, mets, excls = {}, {}, []
    for src, path, need in (("real", a.real, need_real), ("vapp", a.vapp, need_vapp)):
        if not need:
            continue
        if not path.exists():
            print(f"[{src}] {path} not found, skipping")
            continue
        data[src], mets[src], e = load(path, src, a)
        excls.append(e)

    info = None
    if a.metrics.exists():
        info = pd.read_csv(a.metrics)
        info = info[[c for c in ("metric", "group", "group_name", "expected_by_research") if c in info]]
    order = info["metric"].tolist() if info is not None else []

    def ordered(ms):
        return [m for m in order if m in ms] + sorted(m for m in ms if m not in order)

    # ---- metric alignment ------------------------------------------------------
    if "real" in mets and "vapp" in mets:
        r, v = set(mets["real"]), set(mets["vapp"])
        print(f"\nmetrics: {len(r & v)} in both files, {len(r - v)} only in real, {len(v - r)} only in vapp")
        for m in sorted(r - v):
            print(f"  only real: {m}")
        for m in sorted(v - r):
            print(f"  only vapp: {m}")
    if info is not None:
        allm = set().union(*mets.values()) if mets else set()
        miss = [m for m in order if m not in allm]
        if miss:
            print(f"  {len(miss)} metrics of {a.metrics.name} are in neither file: {', '.join(miss[:5])}"
                  + (" ..." if len(miss) > 5 else ""))

    jobs = []
    for ds in a.datasets:
        if ds == "combined":
            if "real" not in data or "vapp" not in data:
                print("\n[combined] needs both files, skipping")
                continue
            common = ordered(set(mets["real"]) & set(mets["vapp"]))
            keep = ["source", "id", "group", "config", "cluster_size", "speedup", "log2_speedup"] + \
                   [f"{p}__{m}" for m in common for p in ("base", "dsm")]
            pairs = pd.concat([data["real"][keep], data["vapp"][keep]], ignore_index=True)
            jobs.append((ds, pairs, common))
        elif ds in data:
            jobs.append((ds, data[ds], ordered(mets[ds])))

    a.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for ds, pairs, ms in jobs:
        if len(pairs) < a.min_pairs:
            print(f"\n[{ds}] only {len(pairs)} usable pairs (< --min-pairs {a.min_pairs}), skipping")
            continue
        if ds == "combined":
            print(f"\n[combined] {len(pairs)} pairs: "
                  + ", ".join(f"{s} {n}" for s, n in pairs["source"].value_counts().items())
                  + f"; {len(ms)} common metrics")
        corr = correlate(pairs, ms, info, a, ds == "combined")
        results[ds] = corr
        corr.to_csv(a.out_dir / f"correlations_{ds}.csv", index=False)
        pairs.to_csv(a.out_dir / f"pairs_used_{ds}.csv", index=False)
        show(ds, corr, a.top)

    if results:
        comp = None
        for ds, c in results.items():
            part = c[["metric", "rank", "rho_base"]].rename(columns={"rank": f"rank_{ds}",
                                                                      "rho_base": f"rho_{ds}"})
            comp = part if comp is None else comp.merge(part, on="metric", how="outer")
        if info is not None:
            comp = info[["metric"] + [c for c in ("group",) if c in info]].merge(comp, on="metric", how="right")
        rk = [c for c in comp if c.startswith("rank_")]
        comp["best_rank"] = comp[rk].min(axis=1)
        comp = comp.sort_values("best_rank").drop(columns="best_rank")
        comp.to_csv(a.out_dir / "top_metrics_comparison.csv", index=False)
        if len(results) > 1:
            n = a.top
            tops = {ds: set(c.dropna(subset=["rho_base"]).head(n)["metric"]) for ds, c in results.items()}
            names = list(tops)
            print(f"\nOverlap of the top {n} lists:")
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    print(f"  {names[i]} & {names[j]}: {len(tops[names[i]] & tops[names[j]])}")
            if len(names) == 3:
                print(f"  all three: {len(set.intersection(*tops.values()))}")
    if excls:
        pd.concat(excls, ignore_index=True).to_csv(a.out_dir / "exclusions.csv", index=False)

    print(f"\nwrote to {a.out_dir}:")
    for f in sorted(a.out_dir.glob("*.csv")):
        print(f"  {f.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
