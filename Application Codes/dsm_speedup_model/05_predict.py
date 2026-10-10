#!/usr/bin/env python3
"""Step 5 - predict the DSM speedup of a NEW (non-cluster) kernel.

1. Profile the normal kernel with the same ncu settings as the sweep:
       ncu --set full --export mykernel ./my_app <args>
2. Export the raw page with base units (important - the model was trained on
   base units):
       ncu --import mykernel.ncu-rep --csv --page raw --print-units base > mykernel_raw.csv
3. Ask the model, describing the DSM version you are thinking of writing:
       python 05_predict.py --raw-csv mykernel_raw.csv --kernel my_kernel \\
           --cluster-size 2 4 8 --remote read

   --remote   how the DSM version touches other blocks' shared memory:
              read (pull data), write (push data), atomic (atomics on remote
              smem). Several are allowed: --remote read write
   --centralized   data lives in ONE block of the cluster (others access it)
   --generic       the "large block" (large_block.cuh / AutoTBC) style

You can also re-predict a kernel that is already in the sweep:
       python 05_predict.py --sweep-tag histogram_n100000_bins6400_blocks64_tpb1024 \\
           --kernel Hist_kernel --cluster-size 2 4 8 --remote atomic

Output: predicted speedup per cluster size, an 80% band taken from the
model's cross-validation errors, how far the kernel sits outside the
training data, and the most similar training kernels with their real
speedups.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import (DEFAULT_OUT_DIR, DEFAULT_SWEEP_DIR, TARGET, TIME_COL, model_frame,
                    read_pairs, signed_log)

ID_COLUMNS = {"ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context",
              "Stream", "Block Size", "Grid Size", "Device", "CC"}


def to_number(value: str):
    value = (value or "").strip()
    if not value or value.lower() in {"n/a", "nan"}:
        return None
    value = value.split("{", 1)[0].strip()
    nums = []
    for item in value.split(";"):
        try:
            nums.append(float(item.strip().replace(",", "")))
        except ValueError:
            return None
    nums = [n for n in nums if math.isfinite(n)]
    return sum(nums) / len(nums) if nums else None


def load_raw_csv(path: Path, kernel: str | None) -> tuple[pd.DataFrame, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    # ncu may print "==PROF==" lines before the table
    start = next((i for i, r in enumerate(rows) if "Kernel Name" in r), None)
    if start is None:
        raise SystemExit(f"{path}: no 'Kernel Name' column - is this an ncu --page raw CSV?")
    header, data = rows[start], rows[start + 1:]
    units = [""] * len(header)
    if data and data[0] and data[0][0] == "":
        units, data = data[0], data[1:]
    col = {n: i for i, n in enumerate(header)}
    tunit = units[col["gpu__time_duration.sum"]] if "gpu__time_duration.sum" in col else ""
    if tunit and tunit.strip() not in ("ns", "nsecond"):
        print(f"WARNING: gpu__time_duration.sum is in '{tunit}', not ns. Export with "
              f"--print-units base or the metric scales will not match the training data.")
    names = sorted({r[col["Kernel Name"]] for r in data})
    if kernel:
        data = [r for r in data if kernel in r[col["Kernel Name"]]]
    if not data:
        raise SystemExit("no launch matches --kernel. Kernels in the file:\n  " + "\n  ".join(names))
    picked = sorted({r[col["Kernel Name"]] for r in data})
    if len(picked) > 1:
        raise SystemExit("more than one kernel matches - pick one with --kernel:\n  "
                         + "\n  ".join(picked))
    recs = []
    for r in data:
        r = r + [""] * (len(header) - len(r))
        rec = {}
        for i, n in enumerate(header):
            if n in ID_COLUMNS:
                continue
            v = to_number(r[i])
            if v is not None:
                rec[n] = v
        if "gpu__time_duration.sum" in rec:
            rec[TIME_COL] = rec["gpu__time_duration.sum"] * 1e-6
        recs.append(rec)
    return pd.DataFrame(recs), picked[0]


def load_sweep_run(sweep: Path, tag: str, kernel: str | None) -> tuple[pd.DataFrame, str]:
    for app_dir in sorted(p for p in sweep.iterdir() if p.is_dir()):
        f = app_dir / "metrics_by_launch.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, low_memory=False)
        df = df[df["tag"] == tag]
        if df.empty:
            continue
        if kernel:
            df = df[df["kernel_base"].astype(str).str.contains(kernel, regex=False)]
        if df.empty:
            raise SystemExit(f"tag {tag} found but no kernel matches '{kernel}'")
        return df, str(df["kernel_base"].iloc[0])
    raise SystemExit(f"tag {tag} not found under {sweep}")


def aggregate(launches: pd.DataFrame) -> pd.Series:
    """Time-weighted mean of every metric across launches (as in step 1)."""
    num = launches.apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.notna().any()]
    w = num[TIME_COL].fillna(0).to_numpy() if TIME_COL in num else np.ones(len(num))
    if len(num) == 1 or w.sum() <= 0:
        return num.mean()
    vals = num.to_numpy(float)
    mask = ~np.isnan(vals)
    agg = np.nansum(vals * w[:, None], 0) / np.maximum((mask * w[:, None]).sum(0), 1e-300)
    out = pd.Series(agg, index=num.columns)
    out[TIME_COL] = num[TIME_COL].sum()
    return out


def design_row(cs: int, remote: list[str], centralized: bool, generic: bool) -> dict:
    return {"cluster_size": cs, "log2_cluster_size": math.log2(cs),
            "dsm_remote_read": int("read" in remote), "dsm_remote_write": int("write" in remote),
            "dsm_remote_atomic": int("atomic" in remote),
            "dsm_centralized": int(centralized), "dsm_generic_large_block": int(generic)}


def nearest(bundle, train: pd.DataFrame, x: pd.Series, n: int = 4) -> pd.DataFrame:
    cols = [c for c in bundle["metrics_used"] if c in train.columns]
    T = signed_log(train[cols].apply(pd.to_numeric, errors="coerce"))
    mu, sd = T.mean(), T.std().replace(0, 1)
    q = signed_log(pd.to_numeric(x.reindex(cols), errors="coerce"))
    d = (((T - mu) / sd - (q - mu) / sd) ** 2).mean(axis=1, skipna=True) ** 0.5
    t = train[["base_tag"]].copy()
    t["distance"] = d.to_numpy()
    best = t.sort_values("distance").drop_duplicates("base_tag").head(n)
    rows = []
    for _, b in best.iterrows():
        sp = train[train.base_tag == b.base_tag].groupby("family")["speedup"]
        rows.append({"baseline run": b.base_tag, "distance": round(b.distance, 2),
                     "real DSM speedups": "; ".join(
                         f"{f.split(':')[1]}: {g.min():.2f}-{g.max():.2f}x" for f, g in sp)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw-csv", type=Path, help="ncu --page raw --print-units base CSV")
    src.add_argument("--sweep-tag", help="a run tag from NCU_all_sweep (for testing)")
    ap.add_argument("--kernel", help="substring of the kernel name to use")
    ap.add_argument("--cluster-size", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--remote", nargs="+", choices=["read", "write", "atomic"], default=["read"])
    ap.add_argument("--centralized", action="store_true")
    ap.add_argument("--generic", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_SWEEP_DIR)
    args = ap.parse_args()

    bundle = joblib.load(args.out_dir / "model.joblib")
    if args.raw_csv:
        launches, kname = load_raw_csv(args.raw_csv, args.kernel)
    else:
        launches, kname = load_sweep_run(args.sweep_dir, args.sweep_tag, args.kernel)
    x = aggregate(launches)
    print(f"kernel       : {kname}  ({len(launches)} launch(es), "
          f"{x.get(TIME_COL, float('nan')):.4f} ms total)")
    print(f"model        : {bundle['name']}")

    used = bundle["metrics_used"]
    missing = [m for m in used if m not in x.index or pd.isna(x[m])]
    if missing:
        print(f"WARNING: {len(missing)}/{len(used)} metrics the model uses are missing from this "
              f"profile (filled with training medians). Profile with --set full.")
    outside = []
    for m in used:
        if m in x.index and pd.notna(x[m]):
            lo, hi = bundle["train_ranges"][m]
            if x[m] < lo or x[m] > hi:
                outside.append(m)
    print(f"novelty      : {len(outside)}/{len(used)} model metrics are outside the training range"
          + (" -> treat the prediction with extra caution" if len(outside) > len(used) // 4 else ""))

    rows = [{**x.to_dict(), **design_row(cs, args.remote, args.centralized, args.generic)}
            for cs in args.cluster_size]
    X = pd.DataFrame(rows)
    pred = np.ravel(bundle["model"].predict(X))
    res = {cv: np.abs(np.asarray(r)) for cv, r in bundle["cv_residuals"].items()}
    q80 = {cv: np.quantile(r, 0.8) for cv, r in res.items()}

    print(f"\nDSM design   : remote {'+'.join(args.remote)}"
          f"{', centralized' if args.centralized else ''}{', generic large block' if args.generic else ''}")
    print(f"\n{'cluster':>8} {'predicted speedup':>18} {'80% band (known-kernel CV)':>28} "
          f"{'80% band (new-kernel CV)':>26}")
    for cs, p in zip(args.cluster_size, pred):
        b1 = f"{2 ** (p - q80['baseline']):.2f}x - {2 ** (p + q80['baseline']):.2f}x"
        b2 = f"{2 ** (p - q80['app']):.2f}x - {2 ** (p + q80['app']):.2f}x"
        verdict = "faster" if p > 0 else "slower"
        print(f"{cs:>8} {2 ** p:>12.3f}x ({verdict}) {b1:>22} {b2:>26}")

    print("\nMost similar baseline kernels in the training data (by the model's metrics):")
    train = model_frame(read_pairs(args.out_dir), bundle["include_cluster1"])
    print(nearest(bundle, train, x).to_string(index=False))
    print("\nThe known-kernel band applies if a similar kernel is in the training data;")
    print("for a genuinely new kind of kernel the wider new-kernel band is the honest one.")


if __name__ == "__main__":
    main()
