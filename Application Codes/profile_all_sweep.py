#!/usr/bin/env python3
"""Profile every BTP application with Nsight Compute, fully automatically.

Run this script on YOUR PC.  It drives the CUDA server over SSH and works
through the applications one by one (mm, atm, histogram, pathfinder, fft),
each over all of its relevant input configurations.  For every configuration:

  1. a job is started on the server, detached from the SSH session
     (nohup + setsid), so a dropped connection or a sleeping laptop never
     kills a running profile;
  2. the job runs `ncu` and exports the report's Raw page to CSV on the server;
  3. the CSV and the program/ncu log (and, with --fetch-reports, the full
     .ncu-rep report) are copied to this PC and verified with SHA-256;
  4. a small state file is written locally, the server copy is deleted, and
     only then does the next configuration start.

When all configurations of an application are done, its combined CSVs
(metrics, kernel summary, best configurations, correlations) are written.

Fault tolerance
---------------
* Connection lost: every SSH call is retried until --reconnect-timeout; the
  server job keeps running meanwhile.
* Script stopped / PC crash / Ctrl-C: just run the SAME command again.  Finished
  configurations are skipped (state files), a finished-but-not-copied job is
  collected, and a job still running on the server is adopted and awaited.
  Ctrl-C (or SIGTERM) stops the running server job cleanly; closing the
  terminal leaves it running and it is adopted on the next run.
* Hung program: `timeout` on the server, plus a watchdog on this side.
* Server job vanished (e.g. server reboot): the configuration is retried
  (--config-retries), then recorded as JOB_LOST and the sweep moves on.
* Corrupted / interrupted transfer: SHA-256 mismatch -> retried; the server
  copy is only deleted after a verified copy exists here.
* Disk space: stops cleanly before this PC or the server runs out.
* GPU exclusivity: never starts a job while another job of this script runs
  on the server (e.g. one left from an earlier, interrupted run).
* Two copies of the script on the same output folder: refused (lock file).

Requirements
------------
This PC: Python 3.8+ and OpenSSH (macOS and Linux have both).
SSH login should use a key (ssh-copy-id USER@HOST) so reconnects need no
password.  With password login you type it once; reconnects then only work
while that first connection is alive.

Examples
--------
python3 profile_all_sweep.py --list                                  # what will run
python3 profile_all_sweep.py --remote jeevan@10.10.68.102 --dry-run  # exact commands
caffeinate -i python3 profile_all_sweep.py --remote jeevan@10.10.68.102
python3 profile_all_sweep.py --remote jeevan@10.10.68.102 --apps mm fft --gpu 0
python3 profile_all_sweep.py --remote jeevan@10.10.68.102 --fetch-reports
python3 profile_all_sweep.py --remote jeevan@10.10.68.102 --retry-failed
python3 profile_all_sweep.py --analyze-only

(`caffeinate -i` keeps a Mac awake; the sweep also survives sleep, it just
waits.)  Without --remote the script profiles on the machine it runs on
(i.e. run it directly on the server).

Output (default: ./NCU_all_sweep next to this script)
-----------------------------------------------------
run_summary.csv                       one row per configuration of this run
all_kernel_summary.csv                per-kernel times for every app
sweep.log                             timestamped event log (reconnects, retries ...)
<app>/raw_csv/<tag>_raw.csv           ncu Raw page: one row per kernel launch
<app>/logs/<tag>.log                  program + ncu output of the profiled run
<app>/reports/<tag>.ncu-rep           full report (only with --fetch-reports)
<app>/state/<tag>.json                completion record used for resuming
<app>/metrics_by_launch.csv           all numeric metrics of all launches + inputs
<app>/kernel_summary.csv              mean/min GPU time per kernel and configuration
<app>/best_configurations.csv         fastest configuration per kernel and problem size
<app>/metric_param_correlations.csv   Pearson r of every metric vs every numeric input

Status values
-------------
Profiled (state file written, skipped on the next run unless --retry-failed/--force):
  OK          program exited 0 and printed no error verdict
  WRONG       the program reported an incorrect result (metrics are still valid)
  FAIL        the program exited non-zero
  NO_KERNELS  ncu ran but no kernel was profiled
  NCU_FAIL    ncu produced no report
  EXPORT_FAIL the report could not be exported to CSV
  TIMEOUT     the run exceeded --timeout
Not finished (no state file; retried once more at the end of the application,
and again on the next run):
  MISSING_BINARY, JOB_LOST, TRANSFER_FAILED
In run_summary.csv the column 'source' tells whether a row was profiled in this
run ("this run") or reused from an earlier one ("earlier run").

Exit code: 0 = all selected configurations finished (whatever their status),
1 = some are not finished or a setup error occurred, 2 = stopped because the
server stayed unreachable or a disk is full, 130 = interrupted (Ctrl-C).
In every case running the same command again continues the sweep.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import itertools
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows is not supported for running jobs
    fcntl = None  # type: ignore

HERE = Path(__file__).resolve().parent
DEFAULT_NCU = "/opt/nvidia/nsight-compute/2026.2.1/ncu"
DEFAULT_REMOTE_ROOT = "~/cuda/btp_apps/Application Codes"
APPS = ("mm", "atm", "histogram", "pathfinder", "fft")

# Name of the job script on the server.  Shell code written by this program
# always spells it as "${S}job.sh" with S=btp_ncu_ so that only real jobs
# contain the literal file name in their command line (used by pgrep).
JOB_PREFIX = "btp_ncu_"
JOB_SCRIPT = JOB_PREFIX + "job.sh"
SPLIT_NAME = 'S=' + JOB_PREFIX  # shell assignment used together with "${S}job.sh"

TIME_METRIC = "gpu__time_duration.sum"
TIME_UNIT_TO_MS = {
    "nsecond": 1e-6, "ns": 1e-6,
    "usecond": 1e-3, "us": 1e-3,
    "msecond": 1.0, "ms": 1.0,
    "second": 1e3, "s": 1e3,
}

# Thread block clusters larger than 8 are "non-portable": they need
# cudaFuncAttributeNonPortableClusterSizeAllowed and are not supported by every
# GPU (e.g. sm_120 parts).  They are excluded unless --allow-nonportable is set.
PORTABLE_CLUSTER_MAX = 8
NONPORTABLE_CLUSTER_MAX = 16
SMEM_PER_BLOCK = 48 * 1024  # dynamic shared memory per block without opt-in (bytes)

# Wrong-result verdicts printed by the programs (searched in program output,
# not in ncu's "==" lines): pathfinder "Result is wrong", histogram "not the
# same", fft "FAILED", atm "mismatch", mm "✗ ERROR".  Other errors (e.g. a
# failed CUDA call) make the program exit non-zero and are reported as FAIL.
WRONG_RESULT = re.compile(r"wrong|not the same|FAILED|mismatch|incorrect|✗", re.IGNORECASE)

# Identity columns of the ncu Raw page that are not metrics.
RAW_ID_COLUMNS = {
    "ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context",
    "Stream", "Block Size", "Grid Size", "Device", "CC",
}

# Extra time allowed after --timeout before this side stops a job itself
# (covers `timeout -k 30` and the CSV export of a large report).
WATCHDOG_EXTRA_S = 900

# Per-configuration limits for every application except mm (mm keeps --timeout).
# The limit bounds the profiling time on the server; the CSV export and copy
# come on top (seconds, small for these apps), so a configuration finishes or
# is stopped well within 15 minutes.
NON_MM_TIMEOUT_S = 600          # histogram, pathfinder, fft: 10 min cap
ATM_TIMEOUT_S = 300             # atm: un-hung runs take ~5 s; a livelocked kernel never ends
CAPPED_WATCHDOG_EXTRA_S = 120   # local watchdog margin for capped configurations
# ncu profiles at most this many kernel launches per run of a non-mm program.
# Only pathfinder.bin comes near it (one launch per row step: 1023 at
# rows=1024, ph=1); every other non-mm program launches <= ~20 kernels.
NON_MM_LAUNCH_COUNT = 100
# atm: transactions per run (the program's default is 1,000,000).  Fewer
# transactions mean a shorter kernel and fewer chances for the lock livelock
# that made single-block runs hang under ncu.
ATM_TRANSACTIONS = 131_072

FINAL_STATUSES = ("OK", "WRONG", "FAIL", "NO_KERNELS", "NCU_FAIL", "EXPORT_FAIL", "TIMEOUT")


class ConnectionLost(Exception):
    """The profiling host stayed unreachable for longer than --reconnect-timeout."""


class StopSweep(Exception):
    """Continuing is pointless (e.g. a disk is full); rerun after fixing it."""


class TransferError(Exception):
    """A file could not be copied and verified after all retries."""


# --------------------------------------------------------------------------- #
# Sweep definitions
# --------------------------------------------------------------------------- #
Params = Dict[str, Any]


@dataclass
class Spec:
    """One executable and the inputs it is swept over.

    ``base`` gives every parameter with its default value (and the key order
    used in tags).  The configurations are the full product of ``cross``
    (``cross_ext`` at --level extended) merged into ``base``.  At --level
    extended, every axis in ``vary_ext`` is additionally varied one at a time
    around each of those configurations.  ``valid`` filters out combinations
    the program cannot run.
    """

    app: str
    variant: str
    binary: str  # relative to the build directory
    base: Params
    cross: Dict[str, Sequence[Any]]
    to_args: Callable[[Params], List[str]]
    cross_ext: Optional[Dict[str, Sequence[Any]]] = None
    vary_ext: Dict[str, Sequence[Any]] = field(default_factory=dict)
    valid: Callable[[Params, argparse.Namespace], bool] = lambda p, o: True
    size_keys: Tuple[str, ...] = ()  # problem-size params for best_configurations
    flops: Optional[Callable[[Params], float]] = None  # work per kernel launch
    timeout_cap: Optional[float] = None  # max profiling seconds per configuration (None = --timeout)
    launch_count: Optional[int] = None   # ncu --launch-count for this executable (None = --launch-count)


@dataclass(frozen=True)
class Config:
    spec: Spec
    params: Tuple[Tuple[str, Any], ...]

    @property
    def app(self) -> str:
        return self.spec.app

    @property
    def variant(self) -> str:
        return self.spec.variant

    @property
    def param_dict(self) -> Params:
        return dict(self.params)

    @property
    def args(self) -> List[str]:
        return self.spec.to_args(self.param_dict)

    @property
    def tag(self) -> str:
        parts = [self.variant] + [f"{k}{v}" for k, v in self.params]
        return safe_name("_".join(parts))


def cuda_sample_flags(*mapping: Tuple[str, str]) -> Callable[[Params], List[str]]:
    """Arguments in the helper_functions.h style: --Flag=value."""
    return lambda p: [f"--{flag}={p[key]}" for key, flag in mapping]


def cluster_ok(c: int, opts: argparse.Namespace) -> bool:
    if c < 1 or c & (c - 1):
        return False
    limit = NONPORTABLE_CLUSTER_MAX if opts.allow_nonportable else PORTABLE_CLUSTER_MAX
    return c <= limit


def config_timeout(opts: argparse.Namespace, spec: Spec) -> float:
    """Profiling time limit of one configuration: --timeout, capped per executable."""
    return opts.timeout if spec.timeout_cap is None else min(opts.timeout, spec.timeout_cap)


def watchdog_extra(spec: Spec) -> float:
    return WATCHDOG_EXTRA_S if spec.timeout_cap is None else CAPPED_WATCHDOG_EXTRA_S


# Limits shared by every non-mm executable (see NON_MM_TIMEOUT_S above).
LIMITS = dict(timeout_cap=NON_MM_TIMEOUT_S, launch_count=NON_MM_LAUNCH_COUNT)
ATM_LIMITS = dict(timeout_cap=ATM_TIMEOUT_S, launch_count=NON_MM_LAUNCH_COUNT)

CLUSTERS = (1, 2, 4, 8, 16)  # 16 is filtered by cluster_ok unless --allow-nonportable


# ---- mm ------------------------------------------------------------------- #
# mm.bin <N> <TILE_SIZE> <BLOCK_SIZE>; the program only accepts these values.
MM = Spec(
    app="mm", variant="mm", binary="mm/mm.bin",
    base={"N": 1024, "tile": 32, "block": 16},
    cross={"N": (1024, 2048, 4096, 8192), "tile": (32, 64, 128), "block": (16, 32)},
    to_args=lambda p: [str(p["N"]), str(p["tile"]), str(p["block"])],
    valid=lambda p, o: p["tile"] % p["block"] == 0 and p["block"] ** 2 <= 1024,
    size_keys=("N",),
    flops=lambda p: 2.0 * p["N"] ** 3,
)


# ---- atm ------------------------------------------------------------------ #
ATM_ACCOUNT_BYTES = 8  # struct BankAccount { uint32_t lock; int32_t value; }


def atm_args(p: Params) -> List[str]:
    args = [
        "--mode", p["mode"],
        "--total-thread-blocks", str(p["tb"]),
        "--total-accounts", str(p["accounts"]),
        "--threads-per-block", str(p["tpb"]),
        "--total-transactions", str(p["tx"]),
    ]
    if p["mode"].startswith("cluster"):
        args += ["--cluster-dim-x", str(p["tb"])]  # cluster size must equal the TB count
    if p["backoff"]:
        args.append("--use-random-backoff")
    return args


def atm_valid(p: Params, opts: argparse.Namespace) -> bool:
    mode, tb, accounts = p["mode"], p["tb"], p["accounts"]
    if mode == "shared":  # all accounts in one block's shared memory
        return tb == 1 and accounts * ATM_ACCOUNT_BYTES <= SMEM_PER_BLOCK
    if mode == "cluster-centralized":  # all accounts in block 0's shared memory
        return cluster_ok(tb, opts) and accounts * ATM_ACCOUNT_BYTES <= SMEM_PER_BLOCK
    if mode == "cluster-distributed":  # accounts split over the cluster's blocks
        return (cluster_ok(tb, opts) and accounts % tb == 0
                and (accounts // tb) * ATM_ACCOUNT_BYTES <= SMEM_PER_BLOCK)
    return True  # global


ATM = Spec(
    app="atm", variant="atm", binary="atm/atm-90.bin",
    base={"mode": "global", "tb": 16, "backoff": 0, "accounts": 1024, "tpb": 1024,
          "tx": ATM_TRANSACTIONS},
    cross={
        "mode": ("global", "shared", "cluster-centralized", "cluster-distributed"),
        "tb": (1, 2, 4, 8, 16),
        "backoff": (0, 1),
    },
    cross_ext={
        "mode": ("global", "shared", "cluster-centralized", "cluster-distributed"),
        "tb": (1, 2, 4, 8, 16, 32, 64),
        "backoff": (0, 1),
    },
    vary_ext={"accounts": (256, 4096), "tpb": (256, 512)},
    to_args=atm_args, valid=atm_valid, size_keys=("accounts",),
    **ATM_LIMITS,
)


# ---- histogram ------------------------------------------------------------ #
HIST_SIZES = (100_000, 10_000_000)
HIST_SIZES_EXT = (100_000, 1_000_000, 10_000_000, 100_000_000)
HIST_FLAGS = (("n", "Array_Size"), ("bins", "Number_of_Bins"),
              ("blocks", "Number_of_Blocks"), ("tpb", "Threads_per_Block"))


def hist_cluster_valid(p: Params, opts: argparse.Namespace) -> bool:
    c = p["cluster"]  # each block holds bins/c bins in shared memory
    return (cluster_ok(c, opts) and p["blocks"] % c == 0 and p["bins"] % c == 0
            and (p["bins"] // c) * 4 <= SMEM_PER_BLOCK)


HISTOGRAM = Spec(
    app="histogram", variant="histogram", binary="histogram/histogram.bin",
    base={"n": 100_000, "bins": 6400, "blocks": 64, "tpb": 1024},
    cross={"n": HIST_SIZES}, cross_ext={"n": HIST_SIZES_EXT},
    vary_ext={"bins": (1024, 12000), "blocks": (32, 128), "tpb": (256, 512)},
    to_args=cuda_sample_flags(*HIST_FLAGS),
    valid=lambda p, o: p["bins"] * 4 <= SMEM_PER_BLOCK,  # all bins in one block's smem
    size_keys=("n", "bins"),
    **LIMITS,
)

HISTOGRAM_CLUSTER = Spec(
    app="histogram", variant="histogram-cluster", binary="histogram/histogram-cluster.bin",
    base={"n": 100_000, "cluster": 2, "bins": 6400, "blocks": 64, "tpb": 1024},
    cross={"n": HIST_SIZES, "cluster": CLUSTERS},
    cross_ext={"n": HIST_SIZES_EXT, "cluster": CLUSTERS},
    vary_ext={"bins": (1024, 12000), "blocks": (32, 128), "tpb": (256, 512)},
    to_args=cuda_sample_flags(*HIST_FLAGS, ("cluster", "Blocks_per_Cluster")),
    valid=hist_cluster_valid, size_keys=("n", "bins"),
    **LIMITS,
)

HISTOGRAM_GENERIC = Spec(
    app="histogram", variant="histogram-generic-cluster",
    binary="histogram/histogram-generic-cluster.bin",
    # Threads_per_Block > 1024 is a "large block" = cluster of tpb/1024 blocks.
    base={"n": 100_000, "tpb": 1024, "bins": 6400, "blocks": 64},
    cross={"n": HIST_SIZES, "tpb": (1024, 2048, 4096, 8192)},
    cross_ext={"n": HIST_SIZES_EXT, "tpb": (1024, 2048, 4096, 8192)},
    vary_ext={"bins": (1024, 12000), "blocks": (32, 128)},
    to_args=cuda_sample_flags(*HIST_FLAGS),
    valid=lambda p, o: cluster_ok(p["tpb"] // 1024, o) and p["tpb"] % 1024 == 0,
    size_keys=("n", "bins"),
    **LIMITS,
)


# ---- pathfinder ----------------------------------------------------------- #
# pyramid_height is honoured only by pathfinder.bin; the other variants force 1.
PATHFINDER = Spec(
    app="pathfinder", variant="pathfinder", binary="pathfinder/pathfinder.bin",
    base={"rows": 1024, "ph": 1},
    cross={"ph": (1, 2, 4, 8)},
    cross_ext={"ph": (1, 2, 4, 8), "rows": (256, 1024, 2048)},
    to_args=cuda_sample_flags(("rows", "rows"), ("ph", "pyramid_height")),
    size_keys=("rows",),
    **LIMITS,
)

# pathfinder-batch: --cols is the width of ONE grid (the program multiplies it
# by num_grids).  4088 = 4 blocks of 1022 columns is the program's default.
PATHFINDER_BATCH = Spec(
    app="pathfinder", variant="pathfinder-batch", binary="pathfinder/pathfinder-batch.bin",
    base={"num_grids": 2, "rows": 8, "cols": 4088},
    cross={"num_grids": (1, 2, 4, 8)},
    vary_ext={"rows": (32, 128)},
    to_args=cuda_sample_flags(("num_grids", "num_grids"), ("rows", "rows"), ("cols", "cols")),
    size_keys=("num_grids", "rows"),
    **LIMITS,
)

PATHFINDER_GRID = Spec(
    app="pathfinder", variant="pathfinder-grid", binary="pathfinder/pathfinder-grid.bin",
    base={"rows": 1024},
    cross={"rows": (1024,)}, cross_ext={"rows": (256, 1024, 2048)},
    to_args=cuda_sample_flags(("rows", "rows")),
    size_keys=("rows",),
    **LIMITS,
)

PATHFINDER_CLUSTER = Spec(
    app="pathfinder", variant="pathfinder-cluster", binary="pathfinder/pathfinder-cluster.bin",
    base={"cluster": 8, "rows": 1024},
    cross={"cluster": (2, 4, 8, 16)},
    vary_ext={"rows": (256, 2048)},
    to_args=cuda_sample_flags(("cluster", "ClusterSize"), ("rows", "rows")),
    valid=lambda p, o: cluster_ok(p["cluster"], o),  # 32704 cols = 32 blocks
    size_keys=("rows",),
    **LIMITS,
)

# pathfinder-batch-cluster: --cols is per grid as above; 4096 is the program's
# default (64 blocks of 64 columns per grid with blockSize 66).  ClusterSize is
# always passed because the program's own default (16) is non-portable.
PATHFINDER_BATCH_CLUSTER = Spec(
    app="pathfinder", variant="pathfinder-batch-cluster",
    binary="pathfinder/pathfinder-batch-cluster.bin",
    base={"cluster": 8, "num_grids": 4, "rows": 8, "cols": 4096},
    cross={"cluster": (2, 4, 8, 16)},
    vary_ext={"num_grids": (1, 2, 8), "rows": (32, 128)},
    to_args=cuda_sample_flags(("cluster", "ClusterSize"), ("num_grids", "num_grids"),
                              ("rows", "rows"), ("cols", "cols")),
    valid=lambda p, o: cluster_ok(p["cluster"], o),
    size_keys=("num_grids", "rows"),
    **LIMITS,
)


# ---- fft ------------------------------------------------------------------ #
FFT_SIZES = (16, 256, 1024, 4096, 16384, 65536)
FFT_SIZES_EXT = tuple(2 ** k for k in range(4, 21, 2))  # 16 ... 1048576

FFT = Spec(
    app="fft", variant="fft", binary="fft/fft.bin",
    base={"size": 16},
    cross={"size": FFT_SIZES}, cross_ext={"size": FFT_SIZES_EXT},
    to_args=cuda_sample_flags(("size", "FFT_size")),
    size_keys=("size",),
    **LIMITS,
)

FFT_CLUSTER = Spec(
    app="fft", variant="fft-cluster", binary="fft/fft-cluster.bin",
    base={"size": 16, "cluster": 1},
    cross={"size": FFT_SIZES, "cluster": CLUSTERS},
    cross_ext={"size": FFT_SIZES_EXT, "cluster": CLUSTERS},
    to_args=cuda_sample_flags(("size", "FFT_size"), ("cluster", "ClusterSize")),
    valid=lambda p, o: cluster_ok(p["cluster"], o),
    size_keys=("size",),
    **LIMITS,
)

FFT_GENERIC = Spec(
    app="fft", variant="fft-generic-cluster", binary="fft/fft-generic-cluster.bin",
    base={"size": 16},
    cross={"size": FFT_SIZES}, cross_ext={"size": FFT_SIZES_EXT},
    to_args=cuda_sample_flags(("size", "FFT_size")),
    size_keys=("size",),
    **LIMITS,
)

SPECS: List[Spec] = [
    MM,
    ATM,
    HISTOGRAM, HISTOGRAM_CLUSTER, HISTOGRAM_GENERIC,
    PATHFINDER, PATHFINDER_BATCH, PATHFINDER_GRID, PATHFINDER_CLUSTER, PATHFINDER_BATCH_CLUSTER,
    FFT, FFT_CLUSTER, FFT_GENERIC,
]
SPECS_BY_VARIANT = {spec.variant: spec for spec in SPECS}


def expand(spec: Spec, opts: argparse.Namespace) -> List[Config]:
    extended = opts.level == "extended"
    cross = (spec.cross_ext or spec.cross) if extended else spec.cross
    vary = spec.vary_ext if extended else {}
    for key in list(cross) + list(vary):
        if key not in spec.base:
            raise ValueError(f"{spec.variant}: parameter '{key}' is missing from base")

    candidates: List[Params] = []
    for values in itertools.product(*cross.values()):
        point = {**spec.base, **dict(zip(cross.keys(), values))}
        candidates.append(point)
        for key, options in vary.items():
            for value in options:
                if value != point[key]:
                    candidates.append({**point, key: value})

    configs, seen = [], set()
    for point in candidates:
        ordered = tuple((key, point[key]) for key in spec.base)
        if ordered in seen or not spec.valid(point, opts):
            continue
        seen.add(ordered)
        configs.append(Config(spec, ordered))
    return configs


def select_configs(opts: argparse.Namespace) -> List[Config]:
    """Selected configurations, grouped by application in APPS order."""
    configs: List[Config] = []
    for app in APPS:
        for spec in SPECS:
            if spec.app != app or (opts.apps and app not in opts.apps):
                continue
            if opts.variants and not any(fnmatch.fnmatch(spec.variant, pat) for pat in opts.variants):
                continue
            configs.extend(expand(spec, opts))
    if opts.match:
        pattern = re.compile(opts.match)
        configs = [cfg for cfg in configs if pattern.search(cfg.tag)]
    return configs


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile all BTP applications with Nsight Compute on the CUDA server and "
                    "bring the results back to this PC, one configuration at a time.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples\n--------", 1)[-1].split("Output (default", 1)[0],
    )
    sel = parser.add_argument_group("what to profile")
    sel.add_argument("--apps", nargs="+", choices=APPS, help="Applications (default: all, in this order).")
    sel.add_argument("--variants", nargs="+", metavar="GLOB",
                     help="Executable variants, glob patterns, e.g. 'fft-*' 'histogram'. "
                          f"Known: {', '.join(SPECS_BY_VARIANT)}")
    sel.add_argument("--match", metavar="REGEX", help="Only configurations whose tag matches REGEX.")
    sel.add_argument("--level", choices=("default", "extended"), default="default",
                     help="'default' = the run_all.sh-style grid; 'extended' = larger sizes plus "
                          "one-at-a-time variation of secondary inputs.")
    sel.add_argument("--allow-nonportable", action="store_true",
                     help=f"Also run cluster sizes up to {NONPORTABLE_CLUSTER_MAX} "
                          f"(default max {PORTABLE_CLUSTER_MAX}).")
    sel.add_argument("--list", action="store_true", help="List the configurations and exit.")
    sel.add_argument("--dry-run", action="store_true",
                     help="Print the commands that would run on the server, without connecting.")

    host = parser.add_argument_group("server")
    host.add_argument("--remote", metavar="USER@HOST",
                      help="Profile on this server over SSH (run the script on your PC). "
                           "Without it, the script profiles on the machine it runs on.")
    host.add_argument("--remote-root",
                      help="'Application Codes' directory on the server (default with --remote: "
                           f"{DEFAULT_REMOTE_ROOT}; without --remote: this script's folder).")
    host.add_argument("--build-dir", help="Build directory on the server (default: <root>/build).")
    host.add_argument("--work-dir", help="Server directory for the running job (default: <root>/NCU_jobs).")
    host.add_argument("--build", action="store_true", help="Run cmake configure + build on the server first.")
    host.add_argument("--gpu", default=os.environ.get("GPU", "1"),
                      help="GPU index as shown by nvidia-smi (default 1, like run_all.sh).")
    host.add_argument("--setup-cmd", default="",
                      help="Shell command run on the server before each profile, "
                           "e.g. 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64'.")
    host.add_argument("--ssh-command", default="ssh", help="ssh client to use (default: ssh).")
    host.add_argument("--ssh-options", default="",
                      help="Extra ssh options, e.g. \"-p 2222 -i ~/.ssh/id_ed25519\".")

    out = parser.add_argument_group("results")
    out.add_argument("--output-dir", type=Path, default=HERE / "NCU_all_sweep",
                     help="Results folder on this PC (default: NCU_all_sweep next to this script).")
    out.add_argument("--fetch-reports", action="store_true",
                     help="Also copy every full .ncu-rep report (~0.5 GB each) to this PC.")
    out.add_argument("--keep-remote-reports", action="store_true",
                     help="Keep every .ncu-rep on the server in <root>/NCU_reports/<app>/.")
    out.add_argument("--force", action="store_true",
                     help="Re-profile configurations that are already finished.")
    out.add_argument("--retry-failed", action="store_true",
                     help="Re-profile finished configurations whose status is not OK.")
    out.add_argument("--analyze-only", action="store_true",
                     help="Do not connect; rebuild the analysis CSVs from the results already here.")
    out.add_argument("--no-correlations", action="store_true",
                     help="Skip metric_param_correlations.csv (can be large).")

    tol = parser.add_argument_group("fault tolerance")
    tol.add_argument("--timeout", type=float, default=3600,
                     help="Maximum profiling time per configuration in seconds (default 3600). "
                          f"Non-mm apps are capped further: atm {ATM_TIMEOUT_S} s, "
                          f"histogram/pathfinder/fft {NON_MM_TIMEOUT_S} s.")
    tol.add_argument("--poll-interval", type=float, default=15,
                     help="Seconds between checks of the running job (default 15).")
    tol.add_argument("--reconnect-timeout", type=float, default=1800,
                     help="How long to keep retrying a lost connection before stopping (default 1800 s).")
    tol.add_argument("--config-retries", type=int, default=2,
                     help="Re-runs of a configuration whose server job disappears (default 2).")
    tol.add_argument("--transfer-retries", type=int, default=3,
                     help="Attempts per file copy before giving up on it (default 3).")
    tol.add_argument("--min-free-gb", type=float, default=5.0,
                     help="Stop before this PC has less free space than this (default 5 GB).")
    tol.add_argument("--min-remote-free-gb", type=float, default=5.0,
                     help="Do not start a job if the server has less free space than this (default 5 GB).")

    ncu = parser.add_argument_group("nsight compute (defaults = ncu's own defaults)")
    ncu.add_argument("--ncu", default=DEFAULT_NCU, help=f"ncu on the server (default: {DEFAULT_NCU}).")
    ncu.add_argument("--set", default="full",
                     help="Section set: basic, detailed, full, roofline, ... ('none' = omit). Default full.")
    ncu.add_argument("--section", action="append", default=[], help="Extra --section (repeatable).")
    ncu.add_argument("--metrics", help="Extra --metrics, e.g. 'all' or a comma-separated list.")
    ncu.add_argument("--kernel-name", help="--kernel-name filter, e.g. 'regex:matmul.*'.")
    ncu.add_argument("--launch-skip", type=int, default=0, help="--launch-skip.")
    ncu.add_argument("--launch-count", type=int, default=0, help="--launch-count (0 = all launches).")
    ncu.add_argument("--replay-mode", choices=("kernel", "application"))
    ncu.add_argument("--cache-control", choices=("all", "none"))
    ncu.add_argument("--clock-control", choices=("base", "boost", "force-boost", "none"))
    ncu.add_argument("--import-source", action="store_true",
                     help="Embed CUDA source in reports (binaries need -lineinfo).")
    ncu.add_argument("--extra-ncu-args", default="", help="Any other ncu arguments, as one string.")

    opts = parser.parse_args(argv)
    if opts.timeout < 1:
        parser.error("--timeout must be at least 1 second")
    if opts.poll_interval < 1:
        parser.error("--poll-interval must be at least 1 second")
    if opts.reconnect_timeout < 0:
        parser.error("--reconnect-timeout must not be negative")
    if opts.config_retries < 0:
        parser.error("--config-retries must not be negative")
    if opts.transfer_retries < 1:
        parser.error("--transfer-retries must be at least 1")
    if opts.launch_skip < 0 or opts.launch_count < 0:
        parser.error("--launch-skip/--launch-count must not be negative")
    if "\n" in opts.setup_cmd:
        parser.error("--setup-cmd must be a single line")
    return opts


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")[:150] or "unknown"


def sh_path(value: str) -> str:
    """Quote one word for bash, keeping a leading '~/' expandable."""
    if value == "~":
        return '"$HOME"'
    if value.startswith("~/"):
        return '"$HOME"/' + shlex.quote(value[2:])
    return shlex.quote(value)


def join_cmd(cmd: Sequence[str]) -> str:
    return " ".join(sh_path(part) for part in cmd)


def to_int(value: Any) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def gb(n_bytes: float) -> str:
    """Human-readable size (the name is historical: MB below 1 GB)."""
    return f"{n_bytes / 1e9:.2f} GB" if n_bytes >= 1e9 else f"{n_bytes / 1e6:.1f} MB"


def to_number(value: str) -> Optional[float]:
    """Reduce a Raw-page field to one number (None for non-numeric fields).

    Handles instance annotations ("3.2 {0}"), semicolon-separated instance
    lists (averaged) and comma digit grouping ("14,887.28").
    """
    value = value.strip()
    if not value or value.lower() in {"n/a", "nan"}:
        return None
    value = value.split("{", 1)[0].strip()
    numbers: List[float] = []
    for item in value.split(";"):
        item = item.strip().replace(",", "")
        try:
            number = float(item)
        except ValueError:
            return None
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return sum(numbers) / len(numbers) if numbers else None


def kernel_base_name(kernel: str) -> str:
    """'void matmul_global<128, 16>(float *, ...)' -> 'matmul_global'."""
    name = kernel.split("(", 1)[0].strip()
    name = re.sub(r"^(void|__global__)\s+", "", name)
    return name.split("<", 1)[0].strip() or kernel


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_scale = math.sqrt(sum((x - x_mean) ** 2 for x in xs))
    y_scale = math.sqrt(sum((y - y_mean) ** 2 for y in ys))
    if x_scale == 0 or y_scale == 0:
        return None
    return numerator / (x_scale * y_scale)


def parse_raw_csv(path: Path, cfg: Config) -> List[Dict[str, Any]]:
    """Convert an ncu Raw-page CSV (one row per kernel launch) to records.

    Row 0 holds metric names, row 1 the units (its first cell is empty),
    every further row is one profiled kernel launch.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.reader(file) if row]
    if not rows:
        return []
    header = rows[0]
    if "Kernel Name" not in header:
        raise ValueError(f"not an ncu Raw-page CSV (no 'Kernel Name' column): {path}")
    data = rows[1:]
    units: List[str] = [""] * len(header)
    if data and data[0] and data[0][0] == "":
        units = data[0] + [""] * (len(header) - len(data[0]))
        data = data[1:]

    col = {name: i for i, name in enumerate(header)}
    params = cfg.param_dict
    records = []
    for row in data:
        row = row + [""] * (len(header) - len(row))
        kernel = row[col["Kernel Name"]]
        record: Dict[str, Any] = {
            "app": cfg.app, "variant": cfg.variant, "tag": cfg.tag, **params,
            "launch_id": row[col["ID"]] if "ID" in col else "",
            "kernel": kernel, "kernel_base": kernel_base_name(kernel),
            "block_dim": row[col["Block Size"]] if "Block Size" in col else "",
            "grid_dim": row[col["Grid Size"]] if "Grid Size" in col else "",
            "_params": tuple(params),
        }
        for index, name in enumerate(header):
            if name in RAW_ID_COLUMNS:
                continue
            number = to_number(row[index])
            if number is None:
                continue
            record[name] = number
            if name == TIME_METRIC:
                factor = TIME_UNIT_TO_MS.get(units[index].strip(), 1e-6)  # base unit is ns
                record["gpu_time_ms"] = number * factor
        records.append(record)
    return records


def ncu_profile_command(opts: argparse.Namespace, report_base: str, binary: str,
                        program_args: List[str], spec: Optional[Spec] = None) -> List[str]:
    """ncu command line; ncu writes <report_base>.ncu-rep."""
    launch_count = opts.launch_count
    if spec is not None and spec.launch_count:
        launch_count = min(launch_count, spec.launch_count) if launch_count else spec.launch_count
    cmd = [opts.ncu, "--force-overwrite", "--export", report_base, "--target-processes", "all"]
    if opts.set and opts.set.lower() != "none":
        cmd += ["--set", opts.set]
    for section in opts.section:
        cmd += ["--section", section]
    if opts.metrics:
        cmd += ["--metrics", opts.metrics]
    if opts.kernel_name:
        cmd += ["--kernel-name", opts.kernel_name]
    if opts.launch_skip:
        cmd += ["--launch-skip", str(opts.launch_skip)]
    if launch_count:
        cmd += ["--launch-count", str(launch_count)]
    if opts.replay_mode:
        cmd += ["--replay-mode", opts.replay_mode]
    if opts.cache_control:
        cmd += ["--cache-control", opts.cache_control]
    if opts.clock_control:
        cmd += ["--clock-control", opts.clock_control]
    if opts.import_source:
        cmd += ["--import-source", "yes"]
    cmd += shlex.split(opts.extra_ncu_args)
    return cmd + [binary, *program_args]


def ncu_export_command(opts: argparse.Namespace, report: str) -> List[str]:
    return [opts.ncu, "--import", report, "--csv", "--page", "raw", "--print-units", "base"]


def fingerprint(opts: argparse.Namespace, cfg: Config) -> str:
    """Identifies the measurement settings of a configuration (not paths/timeouts)."""
    cmd = ncu_profile_command(opts, "<report>", cfg.spec.binary, cfg.args, cfg.spec)
    data = json.dumps({"cmd": cmd, "gpu": str(opts.gpu), "setup": opts.setup_cmd}, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def classify(log_text: str, rc: Optional[int], timed_out: bool, report_present: bool,
             export_code: Optional[str]) -> str:
    program_lines = "\n".join(line for line in log_text.splitlines()
                              if not line.startswith("==") and not line.startswith("#"))
    if timed_out:
        return "TIMEOUT"
    if not report_present:
        return "NO_KERNELS" if "No kernels were profiled" in log_text else "NCU_FAIL"
    if export_code is not None and export_code.strip() != "0":
        return "EXPORT_FAIL"
    if WRONG_RESULT.search(program_lines):
        return "WRONG"
    if rc != 0:
        return "FAIL"
    return "OK"


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_marker(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("status") in FINAL_STATUSES else None


class EventLog:
    """Timestamped messages to the terminal and to <output-dir>/sweep.log."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path

    def __call__(self, message: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        print(line, flush=True)
        if self.path is not None:
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                pass


@dataclass
class LocalPaths:
    raw_csv: Path
    log: Path
    report: Path
    state: Path

    @classmethod
    def of(cls, output_dir: Path, cfg: Config) -> "LocalPaths":
        base = output_dir / cfg.app
        return cls(raw_csv=base / "raw_csv" / f"{cfg.tag}_raw.csv",
                   log=base / "logs" / f"{cfg.tag}.log",
                   report=base / "reports" / f"{cfg.tag}.ncu-rep",
                   state=base / "state" / f"{cfg.tag}.json")


SUMMARY_FIELDS = ["app", "variant", "tag", "status", "source", "exit_code", "profile_s",
                  "launches", "kernels", "report_bytes", "raw_csv", "report", "log", "note",
                  "command"]


def new_row(cfg: Config, paths: LocalPaths) -> Dict[str, Any]:
    row: Dict[str, Any] = {key: "" for key in SUMMARY_FIELDS}
    row.update({"app": cfg.app, "variant": cfg.variant, "tag": cfg.tag, "launches": 0,
                "log": str(paths.log)})
    return row


def reuse_decision(opts: argparse.Namespace, marker: Optional[Dict[str, Any]], fp: str,
                   paths: LocalPaths) -> Optional[str]:
    """None = reuse the earlier result; otherwise the reason to (re-)profile."""
    if marker is None:
        return "not profiled yet"
    if opts.force:
        return "--force"
    if marker.get("fingerprint") != fp:
        return "ncu/GPU settings differ from the earlier run"
    if opts.retry_failed and marker.get("status") != "OK":
        return f"--retry-failed (earlier status {marker.get('status')})"
    if marker.get("csv") and not paths.raw_csv.is_file():
        return "its raw CSV is missing here"
    if opts.fetch_reports and marker.get("report_bytes") and not paths.report.is_file():
        return "--fetch-reports but the report was not copied earlier"
    return None


def reuse_result(cfg: Config, paths: LocalPaths, marker: Optional[Dict[str, Any]],
                 analyze_only: bool) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Summary row + records for a configuration finished in an earlier run."""
    row = new_row(cfg, paths)
    records: List[Dict[str, Any]] = []
    if paths.raw_csv.is_file() and (marker is None or marker.get("csv")):
        row["raw_csv"] = str(paths.raw_csv)
        try:
            records = parse_raw_csv(paths.raw_csv, cfg)
        except (OSError, ValueError) as error:
            row["note"] = f"CSV parse failed: {error}"
    if marker is not None:
        for key in ("status", "exit_code", "profile_s", "report_bytes", "report", "command"):
            row[key] = marker.get(key, "")
        row["source"] = "earlier run"
        row["note"] = row["note"] or marker.get("note", "")
    elif analyze_only and row["raw_csv"]:
        row["status"], row["source"] = "UNKNOWN", "CSV without state file"
    else:
        row["status"] = "NOT_PROFILED"
    row["launches"] = len(records)
    row["kernels"] = ";".join(sorted({r["kernel_base"] for r in records}))
    return row, records


# --------------------------------------------------------------------------- #
# Transport: runs bash scripts on the profiling host (via SSH or locally)
# --------------------------------------------------------------------------- #
@dataclass
class Result:
    rc: int
    out: str
    err: str


class Transport:
    remote = False
    label = "local"

    def __init__(self, opts: argparse.Namespace, log: EventLog) -> None:
        self.opts = opts
        self.log = log

    def argv(self, script: str, batch: bool = True) -> List[str]:
        raise NotImplementedError

    def connection_failed(self, rc: Optional[int]) -> bool:
        return False

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def run(self, script: str, timeout: float = 120.0, stdin: Optional[bytes] = None,
            check: bool = False, retry: bool = True) -> Result:
        """Run a bash script on the host.

        Connection failures (ssh exit 255 or no answer) are retried for up to
        --reconnect-timeout seconds, then ConnectionLost is raised.  Every
        script passed here must be safe to run twice.
        """
        first_failure: Optional[float] = None
        attempt = 0
        while True:
            attempt += 1
            try:
                proc = subprocess.run(self.argv(script), input=stdin if stdin is not None else b"",
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      timeout=timeout)
                result: Optional[Result] = Result(proc.returncode,
                                                  proc.stdout.decode("utf-8", "replace"),
                                                  proc.stderr.decode("utf-8", "replace"))
                lost = self.connection_failed(proc.returncode)
                reason = result.err.strip() if result else ""
            except subprocess.TimeoutExpired:
                result, lost, reason = None, True, f"no answer within {timeout:.0f} s"
            except OSError as error:  # e.g. ssh client missing
                raise RuntimeError(f"cannot run {self.argv('true')[0]}: {error}") from error

            if not lost and result is not None:
                if first_failure is not None:
                    self.log(f"connection to {self.label} restored")
                if check and result.rc != 0:
                    raise RuntimeError(f"command failed on {self.label} (exit {result.rc}): "
                                       f"{(result.err or result.out).strip()[:500]}")
                return result
            if not (retry and self.remote):
                raise ConnectionLost(f"{self.label}: {reason[:300] or 'connection failed'}")
            now = time.monotonic()
            if first_failure is None:
                first_failure = now
                self.log(f"connection problem with {self.label} ({reason[:200] or 'ssh exit 255'}); "
                         f"retrying for up to {self.opts.reconnect_timeout:.0f} s")
            waited = now - first_failure
            if waited >= self.opts.reconnect_timeout:
                raise ConnectionLost(f"{self.label} unreachable for {waited:.0f} s "
                                     f"({reason[:200] or 'ssh exit 255'})")
            time.sleep(max(1.0, min(60.0, 5.0 * attempt, self.opts.reconnect_timeout - waited)))

    def wait_reachable(self) -> None:
        self.run("true", timeout=60)

    def stream(self, path: str, dest: Path, timeout: float) -> Tuple[int, int, str, str]:
        """Copy a host file into dest; returns (exit code, bytes, sha256, stderr)."""
        hasher = hashlib.sha256()
        size = 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile() as err_file, dest.open("wb") as out:
            proc = subprocess.Popen(self.argv("cat -- " + sh_path(path)), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=err_file)
            timer = threading.Timer(timeout, proc.kill)
            timer.daemon = True
            timer.start()
            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    size += len(chunk)
                rc = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
            out.flush()
            os.fsync(out.fileno())
            err_file.seek(0)
            err = err_file.read().decode("utf-8", "replace")
        return rc, size, hasher.hexdigest(), err


class LocalTransport(Transport):
    remote = False

    def __init__(self, opts: argparse.Namespace, log: EventLog) -> None:
        super().__init__(opts, log)
        self.label = f"{socket.gethostname()} (this machine)"

    def argv(self, script: str, batch: bool = True) -> List[str]:
        return ["bash", "-c", script]


class SshTransport(Transport):
    remote = True

    def __init__(self, opts: argparse.Namespace, log: EventLog) -> None:
        super().__init__(opts, log)
        self.host = opts.remote
        self.label = opts.remote
        control_dir = Path.home() / ".ssh"
        control_dir.mkdir(mode=0o700, exist_ok=True)
        self.ssh = shlex.split(opts.ssh_command)
        # User options first: for ssh the first value given for an option wins.
        self.options = [
            *shlex.split(opts.ssh_options),
            "-T",  # never a pseudo-terminal: keeps copied bytes untouched
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={control_dir}/btp-ncu-%C",
            "-o", "ControlPersist=60m",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            "-o", "ConnectTimeout=20",
        ]

    def argv(self, script: str, batch: bool = True) -> List[str]:
        batch_opts = ["-o", "BatchMode=yes"] if batch else []
        return [*self.ssh, *self.options, *batch_opts, self.host, "bash -c " + shlex.quote(script)]

    def connection_failed(self, rc: Optional[int]) -> bool:
        return rc == 255

    def connect(self) -> None:
        """First login (may prompt once), then check that unattended calls work.

        A few quick retries absorb a network blip at start-up; a permanent
        problem (e.g. no key login and no shared connection) is reported
        after about a minute instead of waiting for --reconnect-timeout.
        """
        self.log(f"connecting to {self.host} (a password prompt may appear once) ...")
        returncode = 255
        for attempt in range(1, 4):
            try:
                returncode = subprocess.run(self.argv("true", batch=False)).returncode  # interactive
            except OSError as error:
                raise RuntimeError(f"cannot run {self.ssh[0]}: {error}") from error
            if returncode == 0:
                break
            if attempt < 3:
                self.log(f"ssh login failed (exit {returncode}); trying again in {10 * attempt} s")
                time.sleep(10 * attempt)
        if returncode != 0:
            raise RuntimeError(f"cannot log in to {self.host} with ssh (exit {returncode})")
        last_error: Optional[Exception] = None
        for attempt in range(1, 6):
            try:
                self.run("true", timeout=60, retry=False)  # how all later calls run: never prompts
                return
            except ConnectionLost as error:
                last_error = error
                time.sleep(3 * attempt)
        raise RuntimeError(
            f"unattended ssh to {self.host} keeps failing ({last_error}). "
            f"Set up key login once with: ssh-copy-id {self.host}")

    def close(self) -> None:
        try:
            subprocess.run([*self.ssh, *self.options, "-O", "exit", self.host],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass


# --------------------------------------------------------------------------- #
# Shell snippets used on the host
# --------------------------------------------------------------------------- #
# Every snippet starts with J=<job dir>, R=<report> and S=btp_ncu_ assignments.
# "Is the job alive?" = the pid recorded by the job still runs "$J/${S}job.sh".
SH_ALIVE = r'''job_alive() {
  [ -s "$J/pid" ] || return 1
  pid=$(cat "$J/pid")
  arg=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | sed -n 2p)
  [ "$arg" = "$J/${S}job.sh" ]
}
'''

SH_STATUS = SH_ALIVE + r'''state=none
[ -d "$J" ] && state=prepared
[ -d "$J/launched" ] && state=starting
if [ -s "$J/pid" ]; then
  echo "pid=$(cat "$J/pid")"
  if job_alive; then state=running; else state=dead; fi
fi
if [ -f "$J/exit_code" ]; then state=done; echo "rc=$(cat "$J/exit_code")"; fi
echo "now=$(date +%s)"
for k in start end export_code report_bytes fingerprint; do
  if [ -f "$J/$k" ]; then echo "$k=$(cat "$J/$k")"; fi
done
if [ -f "$J/raw.csv" ]; then echo "csv=1"; fi
if [ -f "$J/output.log" ]; then echo "log=1"; fi
if [ -f "$R" ]; then echo "report=1"; fi
echo "state=$state"
'''

SH_PREPARE = r'''rm -rf -- "$J" && mkdir -p -- "$J" &&
cat > "$J/${S}job.sh.tmp" && mv -f "$J/${S}job.sh.tmp" "$J/${S}job.sh" &&
printf '%s\n' "$FP" > "$J/fingerprint"
'''

# mkdir is atomic: if this snippet is re-run after a lost connection it never
# starts a second copy of the job.
SH_LAUNCH = r'''if mkdir -- "$J/launched" 2>/dev/null; then
  nohup setsid bash "$J/${S}job.sh" > "$J/job.out" 2>&1 < /dev/null &
fi
i=0
while [ "$i" -lt 150 ]; do
  if [ -s "$J/pid" ] || [ -f "$J/exit_code" ]; then echo started; exit 0; fi
  sleep 0.2
  i=$((i + 1))
done
echo "job did not start within 30 s" >&2
exit 3
'''

SH_KILL = SH_ALIVE + r'''if job_alive; then pkill -KILL -s "$pid"; sleep 1; fi
'''

SH_MARK_TIMEOUT = r'''if [ -d "$J" ] && [ ! -f "$J/exit_code" ]; then
  date +%s > "$J/end"
  echo 124 > "$J/exit_code.tmp" && mv -f "$J/exit_code.tmp" "$J/exit_code"
fi
'''

SH_FILE_INFO = r'''[ -f "$F" ] || exit 3
wc -c < "$F" | tr -d ' '
sha256sum < "$F" | cut -d' ' -f1
'''

PGREP_JOBS = "[" + JOB_SCRIPT[0] + "]" + JOB_SCRIPT[1:].replace(".", "[.]")
SH_LIST_JOBS = r'''for p in $(pgrep -f '@PATTERN@'); do
  arg=$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | sed -n 2p)
  case "$arg" in */"${S}job.sh") echo "$p $arg" ;; esac
done
exit 0
'''.replace("@PATTERN@", PGREP_JOBS)

SH_KILL_PID = r'''arg=$(tr '\0' '\n' < "/proc/$P/cmdline" 2>/dev/null | sed -n 2p)
if [ "$arg" = "$A" ]; then pkill -KILL -s "$P"; fi
exit 0
'''

SH_CLEAN_FINISHED = r'''while IFS= read -r t; do
  case "$t" in ''|*/*|.|..) continue ;; esac
  J="$W/$t"
  [ -d "$J" ] || continue
  if [ -s "$J/pid" ]; then
    pid=$(cat "$J/pid")
    arg=$(tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | sed -n 2p)
    [ "$arg" = "$J/${S}job.sh" ] && continue
  fi
  rm -rf -- "$J" && echo "$t"
done
exit 0
'''

SH_TOOLS = r'''missing=""
for c in bash timeout setsid nohup sha256sum pkill pgrep df awk tr sed wc cat mkdir nvidia-smi; do
  command -v "$c" > /dev/null 2>&1 || missing="$missing $c"
done
[ -r /proc/self/cmdline ] || missing="$missing /proc"
echo "$missing"
'''


# --------------------------------------------------------------------------- #
# One configuration's job on the host
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, sweep: "Sweep", cfg: Config, fp: str) -> None:
        self.s = sweep
        self.cfg = cfg
        self.fp = fp
        self.dir = posixpath.join(sweep.work_dir, cfg.tag)
        if not cfg.tag or posixpath.dirname(self.dir) != sweep.work_dir.rstrip("/"):
            raise ValueError(f"unsafe job directory: {self.dir}")
        self.report = posixpath.join(self.dir, "report.ncu-rep")
        self.binary = posixpath.join(sweep.build_dir, cfg.spec.binary)
        self.ncu_cmd = ncu_profile_command(sweep.opts, posixpath.join(self.dir, "report"),
                                           self.binary, cfg.args, cfg.spec)
        self.timeout = config_timeout(sweep.opts, cfg.spec)

    def head(self) -> str:
        return f"J={sh_path(self.dir)}; R={sh_path(self.report)}; {SPLIT_NAME}\n"

    def describe(self) -> str:
        o = self.s.opts
        return (f"cd {sh_path(posixpath.dirname(self.binary))} && CUDA_DEVICE_ORDER=PCI_BUS_ID "
                f"CUDA_VISIBLE_DEVICES={shlex.quote(str(o.gpu))} timeout -k 30 {int(self.timeout)} "
                + join_cmd(self.ncu_cmd))

    def script_text(self) -> str:
        """The detached job: profile, export the Raw page to CSV, record results."""
        o = self.s.opts
        gpu = shlex.quote(str(o.gpu))
        keep_report = o.fetch_reports or o.keep_remote_reports
        lines = [
            "#!/usr/bin/env bash",
            f"# Nsight Compute job for {self.cfg.tag}, written by profile_all_sweep.py",
            f"J={sh_path(self.dir)}",
            f"R={sh_path(self.report)}",
            'echo "$$" > "$J/pid.tmp" && mv -f "$J/pid.tmp" "$J/pid"',
            'date +%s > "$J/start"',
            "{",
            '  echo "## host: $(hostname)   started: $(date \'+%Y-%m-%d %H:%M:%S\')"',
            "  echo '## GPU before profiling:'",
            "  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total "
            f"--format=csv -i {gpu} 2>&1 | sed 's/^/## /'",
            "  echo",
            '} > "$J/output.log" 2>&1',
        ]
        if o.setup_cmd:
            lines.append(o.setup_cmd)
        lines += [
            f"if cd -- {sh_path(posixpath.dirname(self.binary))}; then",
            f"  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} "
            f"timeout -k 30 {int(self.timeout)} {join_cmd(self.ncu_cmd)} >> \"$J/output.log\" 2>&1",
            "  rc=$?",
            "else",
            "  echo '## cannot cd to the binary directory' >> \"$J/output.log\"",
            "  rc=97",
            "fi",
            'date +%s > "$J/end"',
            'if [ -f "$R" ]; then',
            "  wc -c < \"$R\" | tr -d ' ' > \"$J/report_bytes\"",
            f"  {join_cmd(ncu_export_command(o, self.report))} > \"$J/raw.csv.tmp\" 2> \"$J/export.err\"",
            "  erc=$?",
            '  if [ "$erc" -eq 0 ]; then mv -f "$J/raw.csv.tmp" "$J/raw.csv"; else rm -f "$J/raw.csv.tmp"; fi',
            '  echo "$erc" > "$J/export_code"',
        ]
        if not keep_report:
            lines.append('  rm -f -- "$R"')
        lines += [
            "fi",
            'echo "$rc" > "$J/exit_code.tmp" && mv -f "$J/exit_code.tmp" "$J/exit_code"',
            "",
        ]
        return "\n".join(lines)

    def status(self) -> Dict[str, str]:
        result = self.s.t.run(self.head() + SH_STATUS, timeout=60)
        info: Dict[str, str] = {}
        for line in result.out.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                info[key.strip()] = value.strip()
        info.setdefault("state", "none")
        return info

    def prepare(self) -> None:
        script = self.head() + f"FP={shlex.quote(self.fp)}\n" + SH_PREPARE
        self.s.t.run(script, stdin=self.script_text().encode("utf-8"), check=True, timeout=120)

    def launch(self) -> bool:
        result = self.s.t.run(self.head() + SH_LAUNCH, timeout=120)
        if result.rc != 0:
            self.s.log(f"{self.cfg.tag}: job did not start: {result.err.strip()[:200]}")
        return result.rc == 0

    def kill(self, mark_timeout: bool = False, quick: bool = False) -> None:
        script = self.head() + SH_KILL + (SH_MARK_TIMEOUT if mark_timeout else "")
        self.s.t.run(script, timeout=30 if quick else 60, retry=not quick)

    def discard(self, quick: bool = False) -> None:
        """Stop the job if it runs and delete its directory."""
        script = self.head() + SH_KILL + 'rm -rf -- "$J"\n'
        self.s.t.run(script, timeout=30 if quick else 120, retry=not quick)

    def finish_remote(self) -> None:
        """After a verified copy: keep the report if asked, then delete the job directory."""
        script = self.head()
        if self.s.opts.keep_remote_reports:
            keep = posixpath.join(self.s.keep_dir, self.cfg.app)
            script += (f"K={sh_path(keep)}\n"
                       'if [ -f "$R" ]; then mkdir -p -- "$K" && mv -f -- "$R" '
                       f'"$K"/{shlex.quote(self.cfg.tag + ".ncu-rep")}; fi\n')
        script += 'rm -rf -- "$J"\n'
        self.s.t.run(script, timeout=120, check=True)

    def wait(self, prefix: str) -> Dict[str, str]:
        """Poll until the job is done or gone; enforce a watchdog on top of `timeout`."""
        o = self.s.opts
        starting_since: Optional[float] = None
        last_note = time.monotonic()
        watchdog = self.timeout + watchdog_extra(self.cfg.spec)  # timeout -k 30 + CSV export
        while True:
            info = self.status()
            state = info["state"]
            if state in ("done", "dead", "none", "prepared"):
                return info
            now = time.monotonic()
            if state == "starting":
                starting_since = starting_since or now
                if now - starting_since > 120:
                    info["state"] = "dead"
                    return info
            else:  # running
                started, server_now = to_int(info.get("start")), to_int(info.get("now"))
                elapsed = server_now - started if started is not None and server_now is not None else None
                if elapsed is not None and elapsed > watchdog:
                    self.s.log(f"{prefix}: still running {elapsed} s after it started; stopping it")
                    self.kill(mark_timeout=True)
                    continue
                if now - last_note >= 300:
                    shown = f"{elapsed // 60} min" if elapsed is not None else "?"
                    self.s.log(f"{prefix}: still profiling ({shown})")
                    last_note = now
            time.sleep(o.poll_interval)


# --------------------------------------------------------------------------- #
# The sweep: host setup, per-configuration lifecycle, verified transfers
# --------------------------------------------------------------------------- #
class Sweep:
    def __init__(self, opts: argparse.Namespace, log: EventLog) -> None:
        self.opts = opts
        self.log = log
        self.t: Transport = SshTransport(opts, log) if opts.remote else LocalTransport(opts, log)
        self.root = opts.remote_root or (DEFAULT_REMOTE_ROOT if opts.remote else str(HERE))
        self.build_dir = opts.build_dir or posixpath.join(self.root, "build")
        self.work_dir = opts.work_dir or posixpath.join(self.root, "NCU_jobs")
        self.keep_dir = posixpath.join(self.root, "NCU_reports")
        self.gpu_name = ""
        self.active: Optional[Job] = None

    # ---- setup ------------------------------------------------------------ #
    def start(self) -> None:
        o = self.opts
        self.t.connect()
        home = self.t.run('printf "%s" "$HOME"', check=True).out.strip()

        def absolute(path: str, base: str) -> str:
            if path == "~" or path.startswith("~/"):
                return home + path[1:]
            return path if posixpath.isabs(path) else posixpath.join(base, path)

        root = absolute(self.root, home)
        result = self.t.run(f"cd -- {sh_path(root)} && pwd -P")
        if result.rc != 0 or not result.out.strip():
            raise RuntimeError(f"directory not found on {self.t.label}: {root} (see --remote-root)")
        self.root = result.out.strip()
        self.build_dir = absolute(o.build_dir, self.root) if o.build_dir else posixpath.join(self.root, "build")
        self.work_dir = (absolute(o.work_dir, self.root) if o.work_dir
                         else posixpath.join(self.root, "NCU_jobs")).rstrip("/")
        self.keep_dir = posixpath.join(self.root, "NCU_reports")
        if self.work_dir in ("", "/", home):
            raise RuntimeError(f"refusing to use {self.work_dir or '/'} as --work-dir")

        missing = self.t.run(SH_TOOLS, check=True).out.split()
        if missing:
            raise RuntimeError(f"missing on {self.t.label}: {' '.join(missing)}")
        if self.t.run(f"test -x {sh_path(o.ncu)}").rc != 0:
            raise RuntimeError(f"ncu not found on {self.t.label} at {o.ncu} (see --ncu)")
        if o.build:
            self.log(f"building on {self.t.label} ...")
            result = self.t.run(f"cd -- {sh_path(self.root)} && cmake -S . -B {sh_path(self.build_dir)} "
                                f"-DCMAKE_BUILD_TYPE=Release 2>&1 && cmake --build {sh_path(self.build_dir)} -j 2>&1",
                                timeout=7200)
            print(result.out[-3000:], flush=True)
            if result.rc != 0:
                raise RuntimeError("build failed (see output above)")
        result = self.t.run("nvidia-smi --query-gpu=name,compute_cap,driver_version "
                            f"--format=csv,noheader -i {shlex.quote(str(o.gpu))}")
        if result.rc != 0 or not result.out.strip():
            raise RuntimeError(f"GPU {o.gpu} not found on {self.t.label}: "
                               f"{(result.err or result.out).strip()[:300]}")
        self.gpu_name = result.out.strip()
        self.t.run(f"mkdir -p -- {sh_path(self.work_dir)}", check=True)
        self.log(f"host {self.t.label}: GPU [{o.gpu}] {self.gpu_name}")
        self.log(f"build dir {self.build_dir}; job dir {self.work_dir}")

    def close(self) -> None:
        self.t.close()

    def cleanup_finished(self, tags: List[str]) -> None:
        """Delete leftover host directories of configurations already finished here."""
        if not tags:
            return
        script = f"W={sh_path(self.work_dir)}; {SPLIT_NAME}\n" + SH_CLEAN_FINISHED
        result = self.t.run(script, stdin=("\n".join(tags) + "\n").encode("utf-8"), timeout=300)
        removed = [line for line in result.out.splitlines() if line.strip()]
        if removed:
            self.log(f"removed {len(removed)} leftover job folder(s) of finished configurations")

    def wait_for_idle(self) -> None:
        """Never profile while another job of this script is running on the host."""
        deadline: Optional[float] = None
        while True:
            result = self.t.run(SPLIT_NAME + "\n" + SH_LIST_JOBS, timeout=60)
            jobs = [line.split(" ", 1) for line in result.out.splitlines() if " " in line]
            if not jobs:
                return
            now = time.monotonic()
            if deadline is None:
                deadline = now + self.opts.timeout + WATCHDOG_EXTRA_S
                names = ", ".join(posixpath.basename(posixpath.dirname(path)) for _, path in jobs)
                self.log(f"waiting for {len(jobs)} job(s) already running on the host: {names}")
            elif now > deadline:
                self.log("those jobs exceeded the time limit; stopping them")
                for pid, path in jobs:
                    self.t.run(f"P={shlex.quote(pid)}; A={sh_path(path)}\n" + SH_KILL_PID, timeout=60)
                deadline = now + 60
            time.sleep(self.opts.poll_interval)

    def check_remote_space(self) -> None:
        result = self.t.run(f"df -Pk -- {sh_path(self.work_dir)}" + " | awk 'NR==2 {print $4}'",
                            timeout=60)
        free_kb = to_int(result.out)
        if free_kb is not None and free_kb * 1024 < self.opts.min_remote_free_gb * 1e9:
            raise StopSweep(f"only {gb(free_kb * 1024)} free on {self.t.label} in {self.work_dir} "
                            f"(--min-remote-free-gb {self.opts.min_remote_free_gb})")

    def abort_active(self) -> None:
        job, self.active = self.active, None
        if job is None:
            return
        self.log(f"stopping the running job {job.cfg.tag} on {self.t.label} ...")
        try:
            job.discard(quick=True)
            self.log("stopped")
        except (ConnectionLost, RuntimeError, OSError) as error:
            self.log(f"could not stop it ({error}); the next run waits for it or cleans it up")

    # ---- transfers -------------------------------------------------------- #
    def fetch(self, path: str, local: Path, what: str) -> int:
        """Copy a host file here, verified by size and SHA-256; returns its size."""
        o = self.opts
        result = self.t.run(f"F={sh_path(path)}\n" + SH_FILE_INFO, timeout=900)
        if result.rc == 3:
            raise TransferError(f"{what} not found on {self.t.label}: {path}")
        parts = result.out.split()
        if result.rc != 0 or len(parts) < 2 or to_int(parts[0]) is None:
            raise TransferError(f"cannot read {what} on {self.t.label}: {result.err.strip()[:200]}")
        size, digest = int(parts[0]), parts[1]
        local.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(local.parent).free
        if free - size < o.min_free_gb * 1e9:
            raise StopSweep(f"only {gb(free)} free on this PC; {what} needs {gb(size)} "
                            f"(--min-free-gb {o.min_free_gb})")
        part = local.with_name(local.name + ".part")
        bad_copies = 0       # complete copies with wrong content: limited by --transfer-retries
        interrupted = 0      # copies cut off by the connection: limited by --reconnect-timeout
        first_cut: Optional[float] = None
        while True:
            # Generous stall limit (>= 200 KB/s); dead links are caught sooner by ssh keep-alives.
            rc, got, got_digest, err = self.t.stream(path, part, timeout=600 + size / 2e5)
            if rc == 0 and got == size and got_digest == digest:
                os.replace(part, local)
                return size
            if rc == 0:
                bad_copies += 1
                problem = "checksum mismatch" if got == size else f"size {got} instead of {size}"
                self.log(f"{what}: copy {bad_copies}/{o.transfer_retries} was corrupt ({problem})")
                if bad_copies >= o.transfer_retries:
                    break
                time.sleep(min(30, 5 * bad_copies))
                continue
            # The copy was cut off (ssh exit 255, stalled and killed, ...).
            interrupted += 1
            first_cut = first_cut or time.monotonic()
            self.log(f"{what}: copy interrupted (exit {rc}, {got}/{size} bytes) {err.strip()[:150]}")
            if time.monotonic() - first_cut > o.reconnect_timeout or interrupted >= 50:
                break
            self.t.wait_reachable()  # raises ConnectionLost after --reconnect-timeout
            time.sleep(min(30, 2 * interrupted))
        part.unlink(missing_ok=True)
        raise TransferError(f"{what}: could not copy and verify {path}")

    # ---- one configuration ------------------------------------------------ #
    def process(self, cfg: Config, prefix: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        o = self.opts
        paths = LocalPaths.of(o.output_dir, cfg)
        fp = fingerprint(o, cfg)
        marker = read_marker(paths.state)
        reason = reuse_decision(o, marker, fp, paths)
        if reason is None:
            row, records = reuse_result(cfg, paths, marker, analyze_only=False)
            self.log(f"{prefix}: already done ({row['status']}), skipped")
            return row, records
        if marker is not None:
            self.log(f"{prefix}: profiling again: {reason}")
            paths.state.unlink(missing_ok=True)

        row = new_row(cfg, paths)
        job = Job(self, cfg, fp)
        row["command"] = job.describe()

        # 1. A job for this configuration left on the host by an earlier run?
        info = job.status()
        if info["state"] != "none":
            same = info.get("fingerprint") == fp
            if same and info["state"] == "done":
                self.log(f"{prefix}: collecting a job that finished during an earlier run")
                return self.collect_safely(job, info, row, paths, prefix)
            if same and info["state"] in ("running", "starting"):
                self.log(f"{prefix}: waiting for its job still running from an earlier run")
                self.active = job
                info = job.wait(prefix)
                self.active = None
                if info["state"] == "done":
                    return self.collect_safely(job, info, row, paths, prefix)
            job.discard()

        # 2. The executable must exist on the host.
        if self.t.run(f"test -f {sh_path(job.binary)}", timeout=60).rc != 0:
            row["status"], row["note"] = "MISSING_BINARY", f"{job.binary} not found (build it or use --build)"
            self.log(f"{prefix}: MISSING_BINARY {job.binary}")
            return row, []

        # 3. Profile; re-run if the job is lost (e.g. the server rebooted).
        attempts = o.config_retries + 1
        for attempt in range(1, attempts + 1):
            self.wait_for_idle()
            self.check_remote_space()
            self.log(f"{prefix}: profiling" + (f" (attempt {attempt}/{attempts})" if attempt > 1 else ""))
            job.prepare()
            self.active = job
            info = job.wait(prefix) if job.launch() else {"state": "dead"}
            self.active = None
            if info["state"] == "done":
                return self.collect_safely(job, info, row, paths, prefix)
            self.log(f"{prefix}: the job disappeared on the host (state {info['state']})")
            job.discard()
        row["status"], row["note"] = "JOB_LOST", f"job lost {attempts} time(s)"
        return row, []

    def collect_safely(self, job: Job, info: Dict[str, str], row: Dict[str, Any],
                       paths: LocalPaths, prefix: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        try:
            return self.collect(job, info, row, paths, prefix)
        except TransferError as error:
            row["status"], row["note"] = "TRANSFER_FAILED", str(error)
            self.log(f"{prefix}: TRANSFER_FAILED ({error}); results stay on the host and are "
                     "collected on the next run")
            return row, []

    def collect(self, job: Job, info: Dict[str, str], row: Dict[str, Any], paths: LocalPaths,
                prefix: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        o = self.opts
        cfg = job.cfg
        rc = to_int(info.get("rc"))
        start, end = to_int(info.get("start")), to_int(info.get("end"))
        profile_s = end - start if start is not None and end is not None else None
        timed_out = rc == 124 or (rc == 137 and profile_s is not None and profile_s >= job.timeout)
        report_bytes = to_int(info.get("report_bytes"))
        export_code = info.get("export_code")

        # Program + ncu output (copied and verified when the job recorded any).
        remote_part = paths.log.with_name(paths.log.name + ".remote")
        if info.get("log") == "1":
            self.fetch(posixpath.join(job.dir, "output.log"), remote_part, "log")
            log_text = remote_part.read_text(encoding="utf-8", errors="replace")
        else:
            log_text = "## (the job recorded no output)\n"
        status = classify(log_text, rc, timed_out, report_bytes is not None, export_code)
        notes: List[str] = []
        if status == "EXPORT_FAIL":
            err = self.t.run(f"cat -- {sh_path(posixpath.join(job.dir, 'export.err'))}", timeout=60)
            notes.append(f"ncu export failed: {err.out.strip()[:300]}")

        # Raw-page CSV.
        records: List[Dict[str, Any]] = []
        has_csv = info.get("csv") == "1"
        if has_csv:
            self.fetch(posixpath.join(job.dir, "raw.csv"), paths.raw_csv, "raw CSV")
            try:
                records = parse_raw_csv(paths.raw_csv, cfg)
            except (OSError, ValueError) as error:
                notes.append(f"CSV parse failed: {error}")
        else:
            paths.raw_csv.unlink(missing_ok=True)  # never leave an older result behind

        # Full report (optional).
        report_local = ""
        if o.fetch_reports and info.get("report") == "1":
            self.fetch(job.report, paths.report, "report")
            report_local = str(paths.report)
        elif o.fetch_reports:
            paths.report.unlink(missing_ok=True)

        # Local log = header + program/ncu output + trailer.
        header = (f"# config   : {cfg.tag}\n# command  : {job.describe()}\n"
                  f"# host     : {self.t.label}\n# gpu      : [{o.gpu}] {self.gpu_name}\n"
                  f"# collected: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
        trailer = (f"\n# exit code: {rc}   profile time: {profile_s} s   status: {status}"
                   f"{'   timed out' if timed_out else ''}\n")
        write_atomic(paths.log, (header + log_text + trailer).encode("utf-8"))
        remote_part.unlink(missing_ok=True)

        kernels = ";".join(sorted({r["kernel_base"] for r in records}))
        marker = {
            "tag": cfg.tag, "app": cfg.app, "variant": cfg.variant, "params": cfg.param_dict,
            "status": status, "exit_code": rc, "profile_s": profile_s,
            "report_bytes": report_bytes, "report": report_local, "csv": has_csv,
            "launches": len(records), "kernels": kernels, "fingerprint": job.fp,
            "gpu": f"[{o.gpu}] {self.gpu_name}", "host": self.t.label,
            "command": job.describe(), "note": "; ".join(notes),
            "finished": datetime.now().isoformat(timespec="seconds"),
        }
        write_atomic(paths.state, (json.dumps(marker, indent=1) + "\n").encode("utf-8"))
        try:
            job.finish_remote()
        except (RuntimeError, ConnectionLost) as error:
            notes.append(f"server cleanup deferred: {error}")

        row.update({
            "status": status, "source": "this run", "exit_code": rc, "profile_s": profile_s,
            "launches": len(records), "kernels": kernels, "report_bytes": report_bytes or "",
            "raw_csv": str(paths.raw_csv) if has_csv else "", "report": report_local,
            "note": "; ".join(notes),
        })
        size_note = f", report {gb(report_bytes)}" if report_bytes else ""
        self.log(f"{prefix}: {status} ({len(records)} kernel launches, "
                 f"{profile_s if profile_s is not None else '?'} s{size_note})")
        return row, records


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
META_COLUMNS = ["launch_id", "kernel", "kernel_base", "block_dim", "grid_dim", "gpu_time_ms"]


def ordered_union(lists: List[Sequence[str]]) -> List[str]:
    seen: Dict[str, None] = {}
    for items in lists:
        for item in items:
            seen.setdefault(item, None)
    return list(seen)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    """Write a CSV atomically (a crash never leaves a half-written file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def kernel_summary(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Mean/min GPU time per (configuration, kernel)."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record["tag"], record["kernel"])].append(record)
    rows = []
    for (_tag, _kernel), launches in groups.items():
        first = launches[0]
        times = [r["gpu_time_ms"] for r in launches if isinstance(r.get("gpu_time_ms"), float)]
        row = {key: first[key] for key in ("app", "variant", "tag", "kernel_base", "kernel",
                                           "block_dim", "grid_dim")}
        row.update({key: first[key] for key in first["_params"]})
        row["_params"] = first["_params"]
        row["launches"] = len(launches)
        if times:
            mean = sum(times) / len(times)
            row["mean_gpu_time_ms"] = f"{mean:.8f}"
            row["min_gpu_time_ms"] = f"{min(times):.8f}"
            spec = SPECS_BY_VARIANT.get(first["variant"])
            if spec and spec.flops and mean > 0:
                row["gflops"] = f"{spec.flops(first) / (mean * 1e6):.4f}"
        rows.append(row)
    return rows


def best_configurations(summary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fastest configuration per (variant, kernel, problem size)."""
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in summary:
        if not row.get("mean_gpu_time_ms"):
            continue
        spec = SPECS_BY_VARIANT[row["variant"]]
        size = tuple(row.get(key) for key in spec.size_keys)
        groups[(row["variant"], row["kernel_base"], size)].append(row)
    best_rows = []
    for (variant, kernel_base, size), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        spec = SPECS_BY_VARIANT[variant]
        times = [float(r["mean_gpu_time_ms"]) for r in rows]
        best = rows[times.index(min(times))]
        worst = max(times)
        best_rows.append({
            "app": best["app"], "variant": variant, "kernel_base": kernel_base,
            "problem_size": " ".join(f"{k}={v}" for k, v in zip(spec.size_keys, size)),
            "configs_compared": len(rows),
            "best_tag": best["tag"],
            "best_params": " ".join(f"{k}={best[k]}" for k in best["_params"]),
            "best_gpu_time_ms": best["mean_gpu_time_ms"],
            "worst_gpu_time_ms": f"{worst:.8f}",
            "best_vs_worst_speedup": f"{worst / min(times):.4f}" if min(times) > 0 else "",
            "gflops": best.get("gflops", ""),
        })
    return best_rows


def correlations(records: List[Dict[str, Any]], param_keys: List[str],
                 metrics: List[str]) -> List[Dict[str, Any]]:
    """Pearson r of each metric vs each numeric input, per (variant, kernel)."""
    rows = []
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[(record["variant"], record["kernel_base"])].append(record)
    for (variant, kernel_base), group in sorted(groups.items()):
        for param in param_keys:
            values = [r.get(param) for r in group]
            if not all(isinstance(v, (int, float)) for v in values) or len(set(values)) < 2:
                continue
            for metric in metrics:
                pairs = [(float(r[param]), float(r[metric])) for r in group
                         if isinstance(r.get(metric), (int, float))]
                r_value = pearson([p[0] for p in pairs], [p[1] for p in pairs])
                if r_value is not None:
                    rows.append({"variant": variant, "kernel_base": kernel_base, "metric": metric,
                                 "input": param, "samples": len(pairs),
                                 "pearson_r": f"{r_value:.6f}"})
    return rows


def write_analysis(app: str, records: List[Dict[str, Any]], opts: argparse.Namespace
                   ) -> List[Dict[str, Any]]:
    app_dir = opts.output_dir / app
    if not records:
        return []
    param_keys = ordered_union([r["_params"] for r in records])
    fixed = {"app", "variant", "tag", "_params", *META_COLUMNS, *param_keys}
    metrics = sorted({key for record in records for key in record if key not in fixed})

    write_csv(app_dir / "metrics_by_launch.csv",
              ["app", "variant", "tag", *param_keys, *META_COLUMNS, *metrics], records)

    summary = kernel_summary(records)
    summary_fields = ["app", "variant", "tag", *param_keys, "kernel_base", "kernel", "block_dim",
                      "grid_dim", "launches", "mean_gpu_time_ms", "min_gpu_time_ms", "gflops"]
    write_csv(app_dir / "kernel_summary.csv", summary_fields, summary)

    write_csv(app_dir / "best_configurations.csv",
              ["app", "variant", "kernel_base", "problem_size", "configs_compared", "best_tag",
               "best_params", "best_gpu_time_ms", "worst_gpu_time_ms", "best_vs_worst_speedup",
               "gflops"],
              best_configurations(summary))

    if not opts.no_correlations:
        write_csv(app_dir / "metric_param_correlations.csv",
                  ["variant", "kernel_base", "metric", "input", "samples", "pearson_r"],
                  correlations(records, param_keys, metrics))
    return summary


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def acquire_lock(directory: Path) -> Optional[Any]:
    """Exclusive lock on the output folder (None if another sweep holds it)."""
    handle = (directory / ".sweep.lock").open("a+")
    if fcntl is not None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
    return handle


def _sigterm(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def print_plan(opts: argparse.Namespace, configs: List[Config]) -> None:
    if opts.dry_run:
        sweep = Sweep(opts, EventLog(None))  # paths as given; nothing is contacted
        print(f"# host: {opts.remote or 'this machine'}   job dir: {sweep.work_dir}")
        for cfg in configs:
            print(f"# {cfg.tag}\n{Job(sweep, cfg, 'dry-run').describe()}")
    else:
        for cfg in configs:
            print(f"{cfg.app:<11} {cfg.tag:<62} {' '.join(cfg.args)}")
    print(f"\n{len(configs)} configurations (level={opts.level}):")
    for variant, count in Counter(cfg.variant for cfg in configs).items():
        print(f"  {variant:<28} {count}")
    if opts.fetch_reports:
        print(f"--fetch-reports: about {len(configs) * 0.5:.0f} GB of reports at ~0.5 GB each")


RETRY_IN_RUN = ("TRANSFER_FAILED", "JOB_LOST")


Pending = List[Tuple[Config, str, Dict[str, Any]]]


def retry_unfinished(sweep: "Sweep", pending: Pending,
                     record: Callable[[Dict[str, Any], List[Dict[str, Any]]], None],
                     log: EventLog) -> None:
    """One more pass over configurations whose results could not be collected.

    Items are removed from ``pending`` only once their new result is recorded,
    so a stop in the middle still leaves the rest to be reported.
    """
    log(f"retrying {len(pending)} unfinished configuration(s) once more")
    while pending:
        cfg, prefix, _ = pending[0]
        row, records = sweep.process(cfg, prefix + " (retry)")
        pending.pop(0)
        record(row, records)


def main(argv: Optional[Sequence[str]] = None) -> int:
    opts = parse_args(argv)
    opts.output_dir = opts.output_dir.expanduser().resolve()
    try:
        configs = select_configs(opts)
    except (ValueError, re.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    if not configs:
        print("ERROR: no configurations selected.", file=sys.stderr)
        return 1
    if opts.list or opts.dry_run:
        print_plan(opts, configs)
        return 0

    opts.output_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(opts.output_dir)
    if lock is None:
        print(f"ERROR: another sweep is already using {opts.output_dir}", file=sys.stderr)
        return 1
    log = EventLog(opts.output_dir / "sweep.log")
    signal.signal(signal.SIGTERM, _sigterm)

    sweep = None if opts.analyze_only else Sweep(opts, log)
    statuses: Counter = Counter()
    all_summary: List[Dict[str, Any]] = []
    app_records: List[Dict[str, Any]] = []
    current_app: Optional[str] = None
    exit_code = 0

    def finish_app() -> None:
        nonlocal app_records, current_app
        if current_app is not None:
            try:
                summary = write_analysis(current_app, app_records, opts)
                all_summary.extend(summary)
                if summary:
                    log(f"{current_app}: analysis written to {opts.output_dir / current_app}")
            except OSError as error:
                log(f"{current_app}: could not write the analysis: {error}")
        app_records, current_app = [], None

    summary_path = opts.output_dir / ("analysis_summary.csv" if opts.analyze_only else "run_summary.csv")
    summary_file = summary_path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
    writer.writeheader()
    retry_later: Pending = []

    def record(row: Dict[str, Any], records: List[Dict[str, Any]]) -> None:
        writer.writerow(row)
        summary_file.flush()
        statuses[row["status"]] += 1
        app_records.extend(records)

    try:
        log(f"===== {len(configs)} configurations (level={opts.level}) -> {opts.output_dir} =====")
        if sweep is not None:
            sweep.start()
            finished = [cfg.tag for cfg in configs
                        if reuse_decision(opts, read_marker(LocalPaths.of(opts.output_dir, cfg).state),
                                          fingerprint(opts, cfg), LocalPaths.of(opts.output_dir, cfg)) is None]
            if finished:
                log(f"{len(finished)} configuration(s) already finished earlier will be skipped")
            sweep.cleanup_finished(finished)
        for index, cfg in enumerate(configs, 1):
            if cfg.app != current_app:
                if sweep is not None and retry_later:
                    retry_unfinished(sweep, retry_later, record, log)
                finish_app()
                current_app = cfg.app
                count = sum(1 for c in configs if c.app == cfg.app)
                log(f"===== {cfg.app}: {count} configuration(s) =====")
            prefix = f"[{index}/{len(configs)}] {cfg.tag}"
            if sweep is None:
                paths = LocalPaths.of(opts.output_dir, cfg)
                record(*reuse_result(cfg, paths, read_marker(paths.state), analyze_only=True))
                continue
            row, records = sweep.process(cfg, prefix)
            if row["status"] in RETRY_IN_RUN:
                retry_later.append((cfg, prefix, row))  # recorded after the retry pass
            else:
                record(row, records)
        if sweep is not None and retry_later:
            retry_unfinished(sweep, retry_later, record, log)
        finish_app()
    except KeyboardInterrupt:
        exit_code = 130
        log("interrupted")
        if sweep is not None:
            sweep.abort_active()
    except ConnectionLost as error:
        exit_code = 2
        log(f"STOPPED - lost the connection: {error}. A running server job keeps running; "
            "run the same command again to continue.")
    except StopSweep as error:
        exit_code = 2
        log(f"STOPPED - {error}. Fix it and run the same command again to continue.")
    except (RuntimeError, OSError) as error:
        exit_code = 1
        log(f"ERROR - {error}")
    finally:
        for _, _, row in retry_later:  # stopped before their retry: still unfinished
            record(row, [])
        summary_file.close()
        if sweep is not None:
            sweep.close()
    finish_app()  # analysis of a partly processed application after a stop

    if all_summary:
        param_keys = ordered_union([row["_params"] for row in all_summary])
        try:
            write_csv(opts.output_dir / "all_kernel_summary.csv",
                      ["app", "variant", "tag", *param_keys, "kernel_base", "kernel", "block_dim",
                       "grid_dim", "launches", "mean_gpu_time_ms", "min_gpu_time_ms", "gflops"],
                      all_summary)
        except OSError as error:
            log(f"could not write all_kernel_summary.csv: {error}")

    print("\n=== status of the configurations handled in this run ===")
    for status, count in statuses.most_common():
        print(f"  {status:<16} {count}")
    print(f"\nRun summary : {summary_path}")
    print(f"Results     : {opts.output_dir}/<app>/(raw_csv|logs|reports)/ and the per-app CSVs")
    print(f"Event log   : {opts.output_dir / 'sweep.log'}")
    if exit_code in (2, 130):
        print("Run the same command again to continue where it stopped.")
    lock.close()
    if exit_code:
        return exit_code
    unfinished = sum(statuses[s] for s in ("MISSING_BINARY", "JOB_LOST", "TRANSFER_FAILED"))
    if unfinished:
        print(f"{unfinished} configuration(s) are not finished; run the same command again to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # output piped into e.g. `head`
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
