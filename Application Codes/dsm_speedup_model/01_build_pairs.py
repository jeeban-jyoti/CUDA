#!/usr/bin/env python3
"""Step 1 - build the baseline <-> DSM pairs dataset.

For every non-cluster kernel that has a thread-block-cluster / distributed
shared memory (DSM) twin, this script finds the runs of both kernels that
used the same problem configuration and writes one row per pair:

    target   speedup = baseline_total_time / dsm_total_time   (and log2 of it)
    inputs   every ncu metric of the BASELINE kernel (what you can measure
             before you write a DSM version) + the planned DSM design
             (cluster size, remote read / write / atomic, ...)

Multi-launch runs (e.g. the FFT relaunch kernel) are reduced to one row per
run: time = sum over launches, metrics = time-weighted mean over launches.

Inputs  : <sweep>/run_summary.csv and <sweep>/<app>/metrics_by_launch.csv
Outputs : <out>/pairs_dataset.csv   one row per pair, metadata + metrics
          <out>/pairs_summary.csv   same rows, metadata only (easy to read)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from common import (APPS, DEFAULT_OUT_DIR, DEFAULT_SWEEP_DIR, DESIGN_COLS, META_COLS,
                    TIME_COL)

# --------------------------------------------------------------------------- #
# Which kernel is the DSM twin of which.
#   match       : config params that must be equal in both runs
#   cluster     : cluster size of the DSM run (function of the DSM run's params)
#   design      : what the DSM version does with remote shared memory
# --------------------------------------------------------------------------- #
RW = dict(dsm_remote_read=0, dsm_remote_write=0, dsm_remote_atomic=0,
          dsm_centralized=0, dsm_generic_large_block=0)


def design(**kw):
    d = dict(RW)
    d.update(kw)
    return d


def p(row, key, default=None):
    v = row.get(key, default)
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


PAIR_SPECS = [
    # ---- matrix multiplication: shared-memory tiling -> 2x2 cluster ---------
    dict(family="mm:baseline->dsm_pull", app="mm",
         base=("mm", "matmul_baseline"), dsm=("mm", "matmul_dsm_pull"),
         match=["N", "tile", "block"], cluster=lambda r: 4,
         design=design(dsm_remote_read=1)),
    dict(family="mm:baseline->dsm_push", app="mm",
         base=("mm", "matmul_baseline"), dsm=("mm", "matmul_dsm_push"),
         match=["N", "tile", "block"], cluster=lambda r: 4,
         design=design(dsm_remote_write=1)),
    # ---- histogram -----------------------------------------------------------
    dict(family="histogram:Hist_kernel->clusterHistkernel", app="histogram",
         base=("histogram", "Hist_kernel"), dsm=("histogram-cluster", "clusterHistkernel"),
         match=["n", "bins", "blocks", "tpb"], cluster=lambda r: p(r, "cluster"),
         design=design(dsm_remote_atomic=1)),
    dict(family="histogram:Hist_kernel->generic_cluster", app="histogram",
         base=("histogram", "Hist_kernel"), dsm=("histogram-generic-cluster", "Hist_kernel"),
         match=["n", "bins", "blocks"], base_filter={"tpb": 1024},
         cluster=lambda r: max(1, p(r, "tpb") // 1024),
         design=design(dsm_remote_atomic=1, dsm_remote_read=1, dsm_remote_write=1,
                       dsm_generic_large_block=1)),
    # ---- FFT -----------------------------------------------------------------
    dict(family="fft:relaunch->KERNAL_CLUSTER", app="fft",
         base=("fft", "DIT_FFT_MULTIPLE_KERNEL_RELAUNCH"), dsm=("fft-cluster", "KERNAL_CLUSTER"),
         match=["size"], cluster=lambda r: p(r, "cluster"),
         design=design(dsm_remote_read=1)),
    dict(family="fft:relaunch->generic_cluster", app="fft",
         base=("fft", "DIT_FFT_MULTIPLE_KERNEL_RELAUNCH"),
         dsm=("fft-generic-cluster", "FFT_Kernal_shared_mem_2"),
         match=["size"],
         # one large block of size/2 threads, split into 1024-thread blocks
         cluster=lambda r: max(1, math.ceil(p(r, "size") / 2 / 1024)),
         design=design(dsm_remote_read=1, dsm_remote_write=1, dsm_generic_large_block=1)),
    # ---- ATM -----------------------------------------------------------------
    dict(family="atm:global->cluster_centralized", app="atm",
         base=("atm", "atmKernel_globalMem"), dsm=("atm", "atmKernel_clusterCentralized"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=lambda r: p(r, "tb"),
         design=design(dsm_remote_atomic=1, dsm_centralized=1)),
    dict(family="atm:global->cluster_distributed", app="atm",
         base=("atm", "atmKernel_globalMem"), dsm=("atm", "atmKernel_clusterDistributed"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=lambda r: p(r, "tb"),
         design=design(dsm_remote_atomic=1)),
    dict(family="atm:shared->cluster_centralized", app="atm",
         base=("atm", "atmKernel_sharedMem"), dsm=("atm", "atmKernel_clusterCentralized"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=lambda r: p(r, "tb"),
         design=design(dsm_remote_atomic=1, dsm_centralized=1)),
    dict(family="atm:shared->cluster_distributed", app="atm",
         base=("atm", "atmKernel_sharedMem"), dsm=("atm", "atmKernel_clusterDistributed"),
         match=["tb", "backoff", "accounts", "tpb", "tx"], cluster=lambda r: p(r, "tb"),
         design=design(dsm_remote_atomic=1)),
    # ---- pathfinder ----------------------------------------------------------
    dict(family="pathfinder:grid->cluster", app="pathfinder",
         base=("pathfinder-grid", "dynproc_kernel"), dsm=("pathfinder-cluster", "dynproc_kernel"),
         match=["rows"], cluster=lambda r: p(r, "cluster"),
         design=design(dsm_remote_read=1),
         note="default cols differ (grid 8176 vs cluster 32704)",
         quality="mismatched"),
    dict(family="pathfinder:batch->batch_cluster", app="pathfinder",
         base=("pathfinder-batch", "dynproc_kernel"),
         dsm=("pathfinder-batch-cluster", "dynproc_kernel"),
         match=["num_grids", "rows"], cluster=lambda r: p(r, "cluster"),
         design=design(dsm_remote_read=1),
         note="cols 4088 vs 4096, block 1024 vs 66",
         quality="approx"),
]

NON_METRIC = {"app", "variant", "tag", "launch_id", "kernel", "kernel_base",
              "block_dim", "grid_dim", TIME_COL}


def load_launches(sweep: Path) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    frames, params = [], {}
    for app in APPS:
        path = sweep / app / "metrics_by_launch.csv"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        df = pd.read_csv(path, low_memory=False)
        # config params sit between 'tag' and 'launch_id'
        cols = list(df.columns)
        params[app] = cols[cols.index("tag") + 1: cols.index("launch_id")]
        frames.append(df)
        print(f"  {app:<11} {len(df):>4} launches, {df['tag'].nunique():>3} runs")
    launches = pd.concat(frames, ignore_index=True, sort=False)
    all_params = sorted({c for v in params.values() for c in v})
    metric_cols = [c for c in launches.columns if c not in NON_METRIC and c not in all_params]
    launches[metric_cols] = launches[metric_cols].apply(pd.to_numeric, errors="coerce")
    return launches, metric_cols, params


def aggregate_runs(launches: pd.DataFrame, metric_cols: list[str], params) -> pd.DataFrame:
    """One row per (variant, tag, kernel_base): summed time, time-weighted metrics."""
    rows = []
    keys = ["app", "variant", "tag", "kernel_base"]
    for key, g in launches.groupby(keys, sort=False):
        t = pd.to_numeric(g[TIME_COL], errors="coerce")
        w = t.fillna(0).to_numpy()
        vals = g[metric_cols].to_numpy(dtype=float)
        if len(g) == 1 or w.sum() <= 0:
            agg = np.nanmean(vals, axis=0) if len(g) > 1 else vals[0]
        else:
            mask = ~np.isnan(vals)
            num = np.nansum(vals * w[:, None], axis=0)
            den = (mask * w[:, None]).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                agg = np.where(den > 0, num / den, np.nan)
        row = dict(zip(keys, key))
        for c in params.get(key[0], []):
            row[c] = g.iloc[0][c]
        row["launches"] = len(g)
        row["total_time_ms"] = float(t.sum()) if t.notna().any() else np.nan
        row["metrics"] = agg
        rows.append(row)
    return pd.DataFrame(rows)


def same(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def build(sweep: Path, out: Path) -> pd.DataFrame:
    print(f"Reading sweep results from {sweep}")
    status = pd.read_csv(sweep / "run_summary.csv")
    status_by_tag = dict(zip(status["tag"], status["status"]))
    launches, metric_cols, params = load_launches(sweep)
    runs = aggregate_runs(launches, metric_cols, params)
    runs["status"] = runs["tag"].map(status_by_tag).fillna("UNKNOWN")
    print(f"  {len(runs)} (run, kernel) rows, {len(metric_cols)} metric columns")

    pair_rows, feats = [], []
    for spec in PAIR_SPECS:
        bv, bk = spec["base"]
        dv, dk = spec["dsm"]
        base_runs = runs[(runs.variant == bv) & (runs.kernel_base == bk)]
        for k, v in spec.get("base_filter", {}).items():
            base_runs = base_runs[base_runs[k].apply(lambda x: same(x, v))]
        dsm_runs = runs[(runs.variant == dv) & (runs.kernel_base == dk)]
        n_before = len(pair_rows)
        for _, b in base_runs.iterrows():
            for _, d in dsm_runs.iterrows():
                if not all(same(b.get(m), d.get(m)) for m in spec["match"]):
                    continue
                cs = spec["cluster"](d)
                ok = (b["status"] == "OK" and d["status"] == "OK"
                      and b["total_time_ms"] > 0 and d["total_time_ms"] > 0
                      and spec.get("quality") != "mismatched")
                sp = b["total_time_ms"] / d["total_time_ms"] if ok else np.nan
                notes = [spec.get("note", "")]
                if b["status"] != "OK" or d["status"] != "OK":
                    notes.append(f"status base={b['status']} dsm={d['status']}")
                if cs == 1:
                    notes.append("cluster size 1 (no remote DSM traffic)")
                row = {
                    "pair_id": f"P{len(pair_rows) + 1:03d}",
                    "family": spec["family"], "app": spec["app"],
                    "config": " ".join(f"{m}={b.get(m)}" for m in spec["match"]),
                    "match_quality": spec.get("quality", "exact"),
                    "base_variant": bv, "base_tag": b["tag"], "base_kernel": bk,
                    "base_status": b["status"], "base_launches": b["launches"],
                    "dsm_variant": dv, "dsm_tag": d["tag"], "dsm_kernel": dk,
                    "dsm_status": d["status"], "dsm_launches": d["launches"],
                    "base_time_ms": b["total_time_ms"], "dsm_time_ms": d["total_time_ms"],
                    "speedup": sp, "log2_speedup": math.log2(sp) if ok else np.nan,
                    "valid": int(ok), "use_for_model": int(ok and cs > 1),
                    "note": "; ".join(n for n in notes if n),
                    "cluster_size": cs, "log2_cluster_size": math.log2(cs),
                    **spec["design"],
                }
                pair_rows.append(row)
                feats.append(b["metrics"])
        print(f"  {spec['family']:<45} {len(pair_rows) - n_before:>3} pairs")

    meta = pd.DataFrame(pair_rows)
    metrics = pd.DataFrame(np.vstack(feats), columns=metric_cols)
    dataset = pd.concat([meta[META_COLS + DESIGN_COLS], metrics], axis=1)

    out.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(out / "pairs_dataset.csv", index=False)
    meta[META_COLS + DESIGN_COLS].to_csv(out / "pairs_summary.csv", index=False)
    return dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP_DIR,
                    help="folder with run_summary.csv and <app>/metrics_by_launch.csv "
                         "(default: ../NCU_all_sweep)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    ds = build(args.sweep_dir, args.out_dir)
    valid = ds[ds.valid == 1]
    used = ds[ds.use_for_model == 1]
    print()
    print(f"pairs found            : {len(ds)}")
    print(f"valid (both runs OK)   : {len(valid)}")
    print(f"used for model (c > 1) : {len(used)}  "
          f"from {used['base_tag'].nunique()} distinct baseline runs")
    print()
    print("speedup of usable pairs, by family (baseline time / DSM time):")
    g = used.groupby("family")["speedup"]
    print(pd.DataFrame({"pairs": g.size(), "min": g.min(), "median": g.median(),
                        "max": g.max()}).round(3).to_string())
    print(f"\nwrote {args.out_dir / 'pairs_dataset.csv'}")
    print(f"wrote {args.out_dir / 'pairs_summary.csv'}")


if __name__ == "__main__":
    main()
