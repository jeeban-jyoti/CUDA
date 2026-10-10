"""Shared helpers for the DSM-speedup pipeline.

Everything here is imported by the numbered scripts. Nothing in this file
runs on its own.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_SWEEP_DIR = HERE.parent / "NCU_all_sweep"
DEFAULT_OUT_DIR = HERE / "out"

TIME_COL = "gpu_time_ms"
TARGET = "log2_speedup"          # what the models predict
APPS = ["mm", "atm", "fft", "histogram", "pathfinder"]

# Columns of pairs_dataset.csv that are NOT ncu metrics of the baseline.
META_COLS = [
    "pair_id", "family", "app", "config", "match_quality",
    "base_variant", "base_tag", "base_kernel", "base_status", "base_launches",
    "dsm_variant", "dsm_tag", "dsm_kernel", "dsm_status", "dsm_launches",
    "base_time_ms", "dsm_time_ms", "speedup", "log2_speedup",
    "valid", "use_for_model", "note",
]
# Facts about the planned DSM version that a developer knows *before*
# writing it. They are model inputs next to the baseline metrics.
DESIGN_COLS = [
    "cluster_size", "log2_cluster_size",
    "dsm_remote_read", "dsm_remote_write", "dsm_remote_atomic",
    "dsm_centralized", "dsm_generic_large_block",
]

# Metric-name patterns that never describe the kernel (device constants,
# peak values, clocks, driver/profiler bookkeeping). Dropped before analysis.
NOISE_PATTERNS = [
    # "...peak_sustained" is a hardware constant; "...pct_of_peak_sustained_*"
    # is a real utilisation metric and is kept.
    r"^device__attribute", r"(?<!pct_of_)peak_sustained(_\w+)?$", r"^c2clink__", r"^nvlink",
    r"^profiler__", r"^pmsampling", r"^warpsampling", r"^numa__",
    r"__cycles_elapsed\.avg\.per_second$", r"^gpc__cycles_elapsed\.max$",
    r"^dram__cycles_elapsed", r"^nvl", r"^pcie__", r"^gpu__compute_memory_access",
    r"^sm__maximum_warps", r"^launch__func_cache_config", r"^launch__context_id",
    r"^launch__stream_id", r"^launch__device_id", r"^launch__graph",
]
_NOISE_RE = re.compile("|".join(NOISE_PATTERNS))


def is_noise_metric(name: str) -> bool:
    return bool(_NOISE_RE.search(name))


def read_pairs(out_dir: Path) -> pd.DataFrame:
    path = Path(out_dir) / "pairs_dataset.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found - run 01_build_pairs.py first")
    return pd.read_csv(path, low_memory=False)


def metric_columns(df: pd.DataFrame) -> list[str]:
    skip = set(META_COLS) | set(DESIGN_COLS)
    return [c for c in df.columns if c not in skip]


def model_frame(df: pd.DataFrame, include_cluster1: bool = False) -> pd.DataFrame:
    """Rows the correlation and model steps use."""
    keep = df["valid"].astype(bool)
    if not include_cluster1:
        keep &= df["cluster_size"] > 1
    return df[keep].reset_index(drop=True)


def usable_metrics(df: pd.DataFrame, max_nan_frac: float = 0.2,
                   min_unique: int = 3) -> list[str]:
    """Baseline metrics worth analysing on these rows: not hardware/profiler
    noise, mostly present, and actually varying."""
    cols = []
    for c in metric_columns(df):
        if is_noise_metric(c):
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.isna().mean() > max_nan_frac:
            continue
        if s.nunique(dropna=True) < min_unique:
            continue
        cols.append(c)
    return cols


def metric_group(name: str) -> str:
    """Human-readable hardware unit a metric belongs to."""
    n = name.split(":")[-1]
    table = [
        ("dram__", "DRAM"), ("fbpa__", "DRAM"), ("lts__", "L2"), ("syslts__", "L2"),
        ("l1tex__", "L1/shared"), ("idc__", "L1/shared"), ("launch__", "launch config"),
        ("smsp__pcsamp", "stall sampling"), ("smsp__average_warp", "stall reasons"),
        ("smsp__warp_issue_stalled", "stall reasons"), ("smsp__", "SM sub-partition"),
        ("sm__", "SM"), ("sass__", "instruction mix"), ("gpu__", "GPU-wide"),
        ("gpc__", "GPU-wide"), ("derived__", "derived"), ("memory_", "derived"),
    ]
    for prefix, group in table:
        if n.startswith(prefix):
            return group
    return "other"


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * pv.size / (np.arange(pv.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


def signed_log(x):
    """log-compress heavy-tailed metrics while keeping sign: sign(x)*log10(1+|x|)."""
    return np.sign(x) * np.log10(1.0 + np.abs(x))


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def fmt_speedup(log2_value: float) -> str:
    return f"{2.0 ** log2_value:.3f}x"


def safe_float(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None
