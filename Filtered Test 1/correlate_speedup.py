#!/usr/bin/env python3
"""Correlate the 100 baseline ncu metrics with the DSM/TBC speedup.

Pipeline
  1. read <sweep>/<app>/metrics_by_launch.csv for every app, and the run status
     (OK / FAIL / WRONG / TIMEOUT) from <sweep>/run_summary.csv
  2. one row per (variant, run, kernel): time = sum over its launches,
     metrics = time-weighted mean over its launches (matters for fft relaunch
     and pathfinder, which launch the kernel many times)
  3. pair every baseline run with its TBC twin that has the same problem config
     (mapping from Application Codes/dsm_speedup_model/01_build_pairs.py)
  4. speedup = baseline time / TBC time   (> 1 means the TBC version is faster)
  5. correlate each of the 100 baseline metrics with the speedup and sort by
     the absolute value of the correlation

Pairs are used only when both runs are OK and the cluster size is > 1
(a cluster of 1 block has no distributed shared memory traffic).

Run (from this folder, with the venv that already has pandas):
  "../Application Codes/dsm_speedup_model/.venv/bin/python" correlate_speedup.py
  ... correlate_speedup.py --sort pearson          # rank by Pearson instead
  ... correlate_speedup.py --include-cluster1      # also use cluster size 1

Writes, next to this script:
  speedup_pairs.csv          one row per pair: both runs, times, speedup, baseline metrics
  speedup_correlations.csv   one row per metric, sorted by |correlation|
"""
import argparse
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
APPS = ["mm", "atm", "fft", "histogram", "pathfinder"]
TIME_COL = "gpu_time_ms"


def param(name):
    """Cluster size taken straight from one of the TBC run's parameters."""
    return lambda r: int(float(r[name]))


# --------------------------------------------------------------------------- #
# Baseline kernel -> TBC kernel, as in dsm_speedup_model/01_build_pairs.py.
#   base / tbc : (variant, kernel name)
#   match      : config params that must be equal in both runs
#   cluster    : cluster size of the TBC run, from the TBC run's params
#   base_filter: only use baseline runs with these param values
# Two differences from 01_build_pairs.py, both because of this sweep:
#   * mm: the baseline is matmul_global (not matmul_baseline), and the cluster
#     size comes from the run, because mm_cluster.cu now sweeps cluster 1/2/4/8
#     (01_build_pairs.py fixed it at 4).
#   * pathfinder grid -> cluster is left out: 01_build_pairs.py marks it
#     "mismatched" (cols 8176 vs 32704) and never uses its pairs.
# --------------------------------------------------------------------------- #
PAIR_SPECS = [
    dict(family="mm:global->dsm_pull",
         base=("mm", "matmul_global"), tbc=("mm", "matmul_dsm_pull"),
         match=["N", "tile", "block"], cluster=param("cluster")),
    dict(family="mm:global->dsm_push",
         base=("mm", "matmul_global"), tbc=("mm", "matmul_dsm_push"),
         match=["N", "tile", "block"], cluster=param("cluster")),
    dict(family="histogram:Hist_kernel->clusterHistkernel",
         base=("histogram", "Hist_kernel"), tbc=("histogram-cluster", "clusterHistkernel"),
         match=["n", "bins", "blocks", "tpb"], cluster=param("cluster")),
    dict(family="histogram:Hist_kernel->generic_cluster",
         base=("histogram", "Hist_kernel"), tbc=("histogram-generic-cluster", "Hist_kernel"),
         match=["n", "bins", "blocks"], base_filter={"tpb": 1024},
         # one big block of tpb threads, split into 1024-thread blocks
         cluster=lambda r: max(1, int(float(r["tpb"])) // 1024)),
    dict(family="fft:relaunch->KERNAL_CLUSTER",
         base=("fft", "DIT_FFT_MULTIPLE_KERNEL_RELAUNCH"), tbc=("fft-cluster", "KERNAL_CLUSTER"),
         match=["size"], cluster=param("cluster")),
    dict(family="fft:relaunch->generic_cluster",
         base=("fft", "DIT_FFT_MULTIPLE_KERNEL_RELAUNCH"),
         tbc=("fft-generic-cluster", "FFT_Kernal_shared_mem_2"),
         match=["size"],
         # one big block of size/2 threads, split into 1024-thread blocks
         cluster=lambda r: max(1, math.ceil(float(r["size"]) / 2 / 1024))),
    dict(family="atm:global->cluster_centralized",
         base=("atm", "atmKernel_globalMem"), tbc=("atm", "atmKernel_clusterCentralized"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=param("tb")),
    dict(family="atm:global->cluster_distributed",
         base=("atm", "atmKernel_globalMem"), tbc=("atm", "atmKernel_clusterDistributed"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=param("tb")),
    dict(family="atm:shared->cluster_centralized",
         base=("atm", "atmKernel_sharedMem"), tbc=("atm", "atmKernel_clusterCentralized"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=param("tb")),
    dict(family="atm:shared->cluster_distributed",
         base=("atm", "atmKernel_sharedMem"), tbc=("atm", "atmKernel_clusterDistributed"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=param("tb")),
    dict(family="pathfinder:batch->batch_cluster",
         base=("pathfinder-batch", "dynproc_kernel"),
         tbc=("pathfinder-batch-cluster", "dynproc_kernel"),
         match=["num_grids", "rows"], cluster=param("cluster")),
]


def load_runs(sweep, metrics):
    """One row per (variant, tag, kernel) with total time and time-weighted metrics."""
    summary = pd.read_csv(sweep / "run_summary.csv", usecols=["tag", "status"])
    status = dict(zip(summary["tag"], summary["status"]))

    rows = []
    for app in APPS:
        path = sweep / app / "metrics_by_launch.csv"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        df = pd.read_csv(path, low_memory=False)
        cols = list(df.columns)
        params = cols[cols.index("tag") + 1: cols.index("launch_id")]  # config params
        missing = [m for m in metrics if m not in df.columns]
        if missing:
            print(f"  [warn] {app}: {len(missing)} of the metrics are not in {path.name}")
        present = [m for m in metrics if m in df.columns]

        for (variant, tag, kernel), g in df.groupby(["variant", "tag", "kernel_base"], sort=False):
            t = pd.to_numeric(g[TIME_COL], errors="coerce")
            vals = g[present].apply(pd.to_numeric, errors="coerce")
            w = t.fillna(0)
            if len(g) > 1 and w.sum() > 0:
                agg = vals.mul(w, axis=0).sum() / vals.notna().mul(w, axis=0).sum()
            else:
                agg = vals.mean()
            # drop float noise from the weighted mean (24.000000000000004 -> 24),
            # otherwise a metric that is constant looks like it varies
            agg = agg.map(lambda v: float(f"{v:.12g}") if pd.notna(v) else v)
            row = {"app": app, "variant": variant, "tag": tag, "kernel": kernel,
                   "status": status.get(tag, "UNKNOWN"), "launches": len(g),
                   "time_ms": t.sum(min_count=1)}
            row.update(g.iloc[0][params].to_dict())
            row.update(agg.to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def build_pairs(runs, metrics):
    frames = []
    for spec in PAIR_SPECS:
        (bv, bk), (tv, tk), match = spec["base"], spec["tbc"], spec["match"]

        base = runs[(runs["variant"] == bv) & (runs["kernel"] == bk)]
        for key, value in spec.get("base_filter", {}).items():
            base = base[pd.to_numeric(base[key], errors="coerce") == value]

        tbc = runs[(runs["variant"] == tv) & (runs["kernel"] == tk)].copy()
        if base.empty or tbc.empty:
            print(f"  {spec['family']:<42} 0 pairs (no runs found)")
            continue
        tbc["cluster_size"] = tbc.apply(spec["cluster"], axis=1)

        base = base[["app"] + match + ["tag", "status", "time_ms"] + metrics]
        tbc = tbc[match + ["tag", "status", "time_ms", "cluster_size"]]
        # the match params must compare equal as numbers in both runs
        base = base.astype({m: float for m in match})
        tbc = tbc.astype({m: float for m in match})

        p = base.merge(tbc, on=match, suffixes=("_base", "_tbc")).copy()
        p.insert(0, "family", spec["family"])
        p.insert(2, "config", p[match].apply(
            lambda r: " ".join(f"{m}={r[m]:g}" for m in match), axis=1))
        p = p.drop(columns=match)
        print(f"  {spec['family']:<42} {len(p):>4} pairs")
        frames.append(p)

    pairs = pd.concat(frames, ignore_index=True).copy()
    pairs["speedup"] = pairs["time_ms_base"] / pairs["time_ms_tbc"]
    pairs["valid"] = ((pairs["status_base"] == "OK") & (pairs["status_tbc"] == "OK")
                      & (pairs["time_ms_base"] > 0) & (pairs["time_ms_tbc"] > 0))
    # tidy column order: metadata first, then the 100 baseline metrics
    meta = ["family", "app", "config", "cluster_size",
            "tag_base", "status_base", "time_ms_base",
            "tag_tbc", "status_tbc", "time_ms_tbc", "speedup", "valid"]
    return pairs[meta + metrics]


def correlate(pairs, metric_info, sort_by):
    y = pairs["speedup"]
    rows = []
    for _, info in metric_info.iterrows():
        m = info["metric"]
        x = pairs[m]
        ok = x.notna() & y.notna()
        n = int(ok.sum())
        if n >= 5 and x[ok].nunique() > 1:
            pearson = x[ok].corr(y[ok])
            spearman = x[ok].rank().corr(y[ok].rank())  # Spearman = Pearson of ranks
        else:
            pearson = spearman = float("nan")
        rows.append({"metric": m, "group": info["group"], "group_name": info["group_name"],
                     "expected_by_research": info["expected_by_research"],
                     "spearman": spearman, "pearson": pearson, "n_pairs": n})
    out = pd.DataFrame(rows)
    out["abs_" + sort_by] = out[sort_by].abs()
    out = out.sort_values("abs_" + sort_by, ascending=False, na_position="last")
    out.insert(0, "rank", range(1, len(out) + 1))
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", type=Path, default=HERE / "NCU_filtered_sweep",
                    help="folder with run_summary.csv and <app>/metrics_by_launch.csv")
    ap.add_argument("--metrics", type=Path, default=HERE / "metrics_100.csv",
                    help="the shortlist of metrics to correlate")
    ap.add_argument("--sort", choices=["spearman", "pearson"], default="spearman",
                    help="which correlation to sort by (default: spearman)")
    ap.add_argument("--include-cluster1", action="store_true",
                    help="also use TBC runs with cluster size 1")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    metric_info = pd.read_csv(args.metrics)
    metrics = metric_info["metric"].tolist()

    print(f"Reading {args.sweep_dir}")
    runs = load_runs(args.sweep_dir, metrics)
    metrics = [m for m in metrics if m in runs.columns]
    metric_info = metric_info[metric_info["metric"].isin(metrics)]
    print(f"  {len(runs)} (run, kernel) rows, {len(metrics)} metrics\n")

    print("Building baseline -> TBC pairs")
    pairs = build_pairs(runs, metrics)
    use = pairs[pairs["valid"]]
    if not args.include_cluster1:
        use = use[use["cluster_size"] > 1]
    print(f"\n  {len(pairs)} pairs, {int(pairs['valid'].sum())} with both runs OK, "
          f"{len(use)} used for the correlation"
          f"{'' if args.include_cluster1 else ' (cluster size > 1)'}")
    print(f"  speedup of the used pairs: min {use['speedup'].min():.3f}, "
          f"median {use['speedup'].median():.3f}, max {use['speedup'].max():.3f}, "
          f"{int((use['speedup'] > 1).sum())} pairs faster with TBC\n")

    corr = correlate(use, metric_info, args.sort)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out_dir / "speedup_pairs.csv", index=False)
    corr.to_csv(args.out_dir / "speedup_correlations.csv", index=False)

    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 70):
        print(f"Correlation of each baseline metric with speedup, "
              f"sorted by |{args.sort}|:\n")
        print(corr[["rank", "metric", "group", args.sort,
                    "pearson" if args.sort == "spearman" else "spearman",
                    "n_pairs"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    if corr[args.sort].isna().any():
        print("\nNaN = the metric has the same value in every pair, so it cannot correlate.")

    print(f"\nwrote {args.out_dir / 'speedup_pairs.csv'}")
    print(f"wrote {args.out_dir / 'speedup_correlations.csv'}")


if __name__ == "__main__":
    main()
