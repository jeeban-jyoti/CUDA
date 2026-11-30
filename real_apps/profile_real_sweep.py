#!/usr/bin/env python3
"""Profile the 32 real apps with Nsight Compute, through the Filtered Test 1 sweep.

This is a wrapper around ../Filtered Test 1/profile_filtered_sweep.py, exactly
like ../Synthetic DSM/profile_vapp_sweep.py: the same SSH job runner (detached
jobs, resume, SHA-256 verified copies, reconnects), the same 100 ncu metrics and
the same correlation code.  Each app's <app>.cu is uploaded and compiled on the
server automatically (build/real_apps/<app>.bin), only when it changed;
remote_selftest.sh already installs the binaries there, so normally nothing is
compiled.

What is profiled
  Every app has a small table of problem sizes x one second knob (below), and
  every such point runs with cluster sizes 1, 2, 4, 8 (16 with
  --allow-nonportable).  For every (point, cluster) there are two ncu jobs:
    base  ncu --kernel-name baseline_non_dsm_kernel   ./app.bin ... run=1 check=0
    dsm   ncu --kernel-name dsm_implemented_kernel    ./app.bin ... run=2 check=0
  The baseline does not depend on the cluster size for 26 of the apps, so their
  base job runs once per point (at the smallest cluster size).  atm, fft,
  dot_product, stats_reduce, histogram and kmeans size their baseline grid
  with the cluster size, so their base job runs for every cluster size.
  Before ncu, the dsm job runs the program once WITHOUT ncu (run=0 check=1
  reps=5 warmup=1): that gives the real speedup (CUDA-event times of both
  versions, the RESULT line) and checks the results at full speed.

Sweep levels (--sweep)
  preset   the middle problem size, default second knob: 32 points, 128 dsm jobs
  default  3 sizes x 2 values of the second knob: 192 points, 768 dsm jobs (+300 base)
  full     default + the other cluster shapes (cshape 1 and 2) of the 2-D/3-D apps

Statuses (state files, resumable)
  OK, WRONG, FAIL, NO_KERNELS, NCU_FAIL, EXPORT_FAIL, TIMEOUT  as in profile_filtered_sweep.py
  DSM_SKIPPED  the cluster cannot be scheduled on this GPU (exit code 3)
  NO_FIT       the problem does not fit (device memory / baseline shared memory, exit code 4)
  INVALID      the knob combination is not allowed (exit code 1)
  CUDA_ERROR   a CUDA call failed (exit code 2)
  --retry-failed retries everything that is not OK except DSM_SKIPPED, NO_FIT and
  INVALID (they would only fail again); --retry-skipped retries those too.

Examples
  python3 profile_real_sweep.py --list                                  # what will run
  python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --app-limit 1 --sweep preset --no-correlations
  caffeinate -i python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --sweep preset --no-correlations
  caffeinate -i python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --no-correlations
  python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --retry-failed --no-correlations
  python3 profile_real_sweep.py --apps mm fft --remote ...             # some apps only
  python3 profile_real_sweep.py --analyze-only                          # redo the CSVs

Every option of profile_filtered_sweep.py works here too (--apps, --match,
--timeout, --gpu, --retry-failed, --force, --dry-run, ...).  Extra options:
  --sweep preset|default|full   size of the sweep (default: default)
  --app-limit N         only the first N apps (in the order of APP_TABLE below, after --apps)
  --clusters C ...      cluster sizes (default 1 2 4 8; 16 is added by --allow-nonportable)
  --launch-cap N        ncu profiles at most N kernel launches per job (default 50)
  --timing-reps N       timed repetitions of the un-profiled run (default 5)
  --timing-timeout S    time limit of the un-profiled run (default 300 s)
  --no-timing           skip the un-profiled run (speedup then = ncu kernel-time sums)
  --retry-skipped       with --retry-failed: also retry DSM_SKIPPED, NO_FIT, INVALID

Output (default ./NCU_real_sweep): everything profile_filtered_sweep.py writes
(<app>/metrics_by_launch.csv has the 100 metrics of every profiled launch, with
role/point/cluster/every knob as columns; <app>/logs/<tag>.log has the program
output of the ncu run and, in lines starting with "#T ", of the timing run), plus

  real_pairs.csv   one row per (app, point, cluster): knobs, statuses, the timing
                   run's RESULT line (base_ms, dsm_ms, speedup, launches, smem,
                   max_active_clusters, ...), and the 100 metrics of the baseline
                   (base__<metric>) AND of the DSM kernel (dsm__<metric>)
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import posixpath
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
SWEEP_CANDIDATES = [HERE.parent / "Filtered Test 1" / "profile_filtered_sweep.py",
                    HERE.parent / "filtered_test_1" / "profile_filtered_sweep.py",
                    HERE / "profile_filtered_sweep.py"]

K, M = 1024, 1024 * 1024


def sq(*sides: int, x: str = "nx", y: str = "ny") -> List[Dict[str, int]]:
    return [{x: s, y: s} for s in sides]


# --------------------------------------------------------------------------- #
# The sweep table.  sizes: problem sizes, small -> large (preset = the middle
# one); axis: one more knob, its first value is used by the preset; fixed:
# knobs set for every run (fewer iterations than the app defaults, so that a
# job stays short under ncu); per_cluster: the baseline depends on the cluster
# size; shapes: extra cshape values for --sweep full.
# --------------------------------------------------------------------------- #
APP_TABLE: List[Dict[str, Any]] = [
    dict(app="jacobi2d", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"steps": [4, 2]},
         fixed={"iters": 32}, shapes=[1, 2]),
    dict(app="jacobi3d", cat="stencil",
         sizes=[{"nx": s, "ny": s, "nz": s} for s in (128, 256, 512)], axis={"zchunk": [64, 32]},
         fixed={"iters": 4}, shapes=[1, 2]),
    dict(app="wave_fd", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"radius": [4, 2]},
         fixed={"iters": 16, "steps": 2}, shapes=[1, 2]),
    dict(app="game_of_life", cat="stencil", sizes=sq(2048, 4096, 8192), axis={"steps": [8, 4]},
         fixed={"iters": 32}, shapes=[1, 2]),
    dict(app="hotspot", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"steps": [4, 2]},
         fixed={"iters": 32}, shapes=[1, 2]),
    dict(app="srad", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"tile_y": [32, 16]},
         fixed={"iters": 10}, shapes=[1, 2]),
    dict(app="lbm_d2q9", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"steps": [2, 1]},
         fixed={"iters": 16}, shapes=[1, 2]),
    dict(app="shallow_water", cat="stencil", sizes=sq(1024, 2048, 4096), axis={"steps": [4, 2]},
         fixed={"iters": 16}, shapes=[1, 2]),
    dict(app="gaussian_blur", cat="filter",
         sizes=[{"nx": 1920, "ny": 1080}, {"nx": 3840, "ny": 2160}, {"nx": 7680, "ny": 4320}],
         axis={"radius": [8, 4]}, shapes=[1, 2]),
    dict(app="box_blur", cat="filter", sizes=sq(2048, 4096, 8192), axis={"radius": [12, 4]}, shapes=[1, 2]),
    dict(app="sobel", cat="filter", sizes=sq(2048, 4096, 8192), axis={"ksize": [3, 5]}, shapes=[1, 2]),
    dict(app="laplacian", cat="filter", sizes=sq(2048, 4096, 8192), axis={"radius": [4, 8]}, shapes=[1, 2]),
    dict(app="conv2d", cat="filter", sizes=sq(1024, 2048, 4096), axis={"radius": [3, 6]}, shapes=[1, 2]),
    dict(app="separable_conv", cat="filter", sizes=sq(2048, 4096, 8192), axis={"radius": [8, 4]}),
    dict(app="transpose", cat="tile", sizes=sq(2048, 4096, 8192, x="rows", y="cols"),
         axis={"tile": [32, 16]}),
    dict(app="lu_decomp", cat="tile", sizes=[{"n": s} for s in (512, 1024, 2048)],
         axis={"tile": [32, 16]}, shapes=[1, 2]),
    dict(app="cholesky", cat="tile", sizes=[{"n": s} for s in (512, 1024, 2048)],
         axis={"tile": [32, 16]}, shapes=[1, 2]),
    dict(app="mm", cat="tile", sizes=[{"m": s, "n": s, "k": s} for s in (1024, 2048, 4096)],
         axis={"tile": [128, 64]}, shapes=[1, 2]),
    dict(app="dot_product", cat="reduction", sizes=[{"n": s} for s in (256 * K, 1 * M, 4 * M)],
         axis={"bx": [256, 128]}, fixed={"batch": 64}, per_cluster=True),
    dict(app="prefix_sum", cat="reduction", sizes=[{"n": s} for s in (4 * M, 16 * M, 64 * M)],
         axis={"ipt": [8, 4]}),
    dict(app="stats_reduce", cat="reduction", sizes=[{"len": s} for s in (4 * K, 16 * K, 64 * K)],
         axis={"bx": [256, 128]}, fixed={"nseg": 4096}, per_cluster=True),
    dict(app="kmeans", cat="reduction", sizes=[{"n": s} for s in (256 * K, 1 * M, 4 * M)],
         axis={"k": [16, 64]}, fixed={"iters": 5}, per_cluster=True),
    dict(app="histogram", cat="reduction", sizes=[{"n": s} for s in (4 * M, 16 * M, 64 * M)],
         axis={"bins": [4096, 16384]}, per_cluster=True),
    dict(app="needleman_wunsch", cat="dp", sizes=[{"n": s} for s in (2048, 4096, 8192)],
         axis={"tile": [32, 16]}),
    dict(app="smith_waterman", cat="dp", sizes=[{"n": s} for s in (2048, 4096, 8192)],
         axis={"tile": [32, 16]}),
    dict(app="pathfinder", cat="dp", sizes=[{"cols": s} for s in (64 * K, 256 * K, 1 * M)],
         axis={"ph": [20, 10]}, fixed={"rows": 512}),
    dict(app="nbody", cat="particle", sizes=[{"n": s} for s in (16 * K, 32 * K, 64 * K)],
         axis={"tile": [1024, 512]}, fixed={"iters": 2}),
    dict(app="lavamd", cat="particle", sizes=[{"boxes": s} for s in (8, 12, 16)],
         axis={"ppb": [100, 50]}, shapes=[0, 1], shape0=3),
    dict(app="bfs", cat="graph", sizes=[{"side": s} for s in (1024, 2048, 4096)],
         axis={"rewire": [100, 10]}),
    dict(app="spmv", cat="graph", sizes=[{"n": s} for s in (512 * K, 2 * M, 8 * M)],
         axis={"far": [10000, 1000]}),
    dict(app="atm", cat="sync", sizes=[{"accounts": s} for s in (2048, 8192, 32768)],
         axis={"hot": [0, 20]}, per_cluster=True),
    dict(app="fft", cat="signal",
         sizes=[{"n": 1024, "batch": 16384}, {"n": 4096, "batch": 4096}, {"n": 16384, "batch": 1024}],
         axis={"bx": [256, 128]}, per_cluster=True),
]
TABLE = {row["app"]: row for row in APP_TABLE}
REAL_APPS = tuple(row["app"] for row in APP_TABLE)

BASE_KERNEL, DSM_KERNEL = "baseline_non_dsm_kernel", "dsm_implemented_kernel"
EXPECTED_STATUSES = ("DSM_SKIPPED", "NO_FIT", "INVALID")   # deterministic: not retried by --retry-failed
NEW_STATUSES = EXPECTED_STATUSES + ("CUDA_ERROR",)
RESULT_FIELDS = ["status", "base_ms", "dsm_ms", "speedup", "base_launches", "dsm_launches", "base_smem",
                 "dsm_smem", "cluster_dims", "max_active_clusters", "base_blocks_per_sm"]
META = ("role", "point", "cluster")


def load_sweep_module(path: Optional[Path]):
    for cand in ([path] if path else SWEEP_CANDIDATES):
        if cand and cand.is_file():
            spec = importlib.util.spec_from_file_location("profile_filtered_sweep", cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["profile_filtered_sweep"] = mod
            spec.loader.exec_module(mod)
            return mod
    sys.exit("profile_filtered_sweep.py not found; put this folder next to 'Filtered Test 1' "
             "or pass --sweep-script")


def parse_result(lines: Sequence[str], prefix: str = "RESULT ") -> Optional[Dict[str, str]]:
    """key=value fields of the last RESULT line (lines already stripped of any prefix)."""
    found = None
    for line in lines:
        if line.startswith(prefix):
            found = line
    if found is None:
        return None
    out = {}
    for word in found[len(prefix):].split():
        if "=" in word:
            k, v = word.split("=", 1)
            out[k] = v
    return out


def timing_of(log_text: str) -> Tuple[Optional[Dict[str, str]], Optional[int]]:
    """RESULT fields and exit code of the un-profiled run ("#T " lines of a job log)."""
    lines = [l[3:] for l in log_text.splitlines() if l.startswith("#T ")]
    rc = None
    for l in lines:
        if l.startswith("exit="):
            try:
                rc = int(l[5:].strip())
            except ValueError:
                pass
    return parse_result(lines), rc


# --------------------------------------------------------------------------- #
# Configurations
# --------------------------------------------------------------------------- #
@dataclass
class Point:
    app: str
    pid: str           # s<size>a<axis>[h<shape>]; base jobs use the part without h
    base_pid: str
    knobs: Dict[str, int]


def app_points(row: Dict[str, Any], level: str) -> List[Point]:
    sizes, (axis_key, axis_vals) = row["sizes"], next(iter(row["axis"].items()))
    fixed = row.get("fixed", {})
    if level == "preset":
        size_ids, axis_ids = [len(sizes) // 2], [0]
    else:
        size_ids, axis_ids = range(len(sizes)), range(len(axis_vals))
    shapes: List[Optional[int]] = [None]
    if level == "full":
        shapes += list(row.get("shapes", []))
    pts = []
    for si, ai, sh in itertools.product(size_ids, axis_ids, shapes):
        knobs = {**sizes[si], axis_key: axis_vals[ai], **fixed}
        if sh is not None:
            knobs["cshape"] = sh
        elif "shape0" in row:
            knobs["cshape"] = row["shape0"]
        base_pid = f"s{si}a{ai}"
        pts.append(Point(row["app"], base_pid + (f"h{sh}" if sh is not None else ""), base_pid, knobs))
    return pts


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--sweep-script", type=Path)
    pre.add_argument("--sweep", choices=("preset", "default", "full"), default="default")
    pre.add_argument("--app-limit", type=int)
    pre.add_argument("--clusters", type=int, nargs="+")
    pre.add_argument("--launch-cap", type=int, default=50)
    pre.add_argument("--timing-reps", type=int, default=5)
    pre.add_argument("--timing-warmup", type=int, default=1)
    pre.add_argument("--timing-timeout", type=int, default=300)
    pre.add_argument("--no-timing", action="store_true")
    pre.add_argument("--retry-skipped", action="store_true")
    mine, rest = pre.parse_known_args(argv)
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)   # options of the sweep module we also need
    peek.add_argument("--apps", nargs="+")
    peek.add_argument("--allow-nonportable", action="store_true")
    peek.add_argument("--output-dir")
    seen, _ = peek.parse_known_args(rest)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    pfs = load_sweep_module(mine.sweep_script)

    clusters = mine.clusters or ([1, 2, 4, 8, 16] if seen.allow_nonportable else [1, 2, 4, 8])
    if any(c not in (1, 2, 4, 8, 16) for c in clusters):
        sys.exit("--clusters: allowed values are 1 2 4 8 16")
    if 16 in clusters and not seen.allow_nonportable:
        rest.append("--allow-nonportable")
    clusters = sorted(set(clusters))
    selected = [a for a in REAL_APPS if not seen.apps or a in seen.apps]
    if mine.app_limit:
        selected = selected[: mine.app_limit]
    timing_on = not mine.no_timing

    # ---- one Spec per app; role/point/cluster are parameters ----------------- #
    def to_args(p: Dict[str, Any]) -> List[str]:
        knobs = [f"{k}={v}" for k, v in p.items() if k not in META]
        return knobs + [f"cluster={p['cluster']}", f"run={1 if p['role'] == 'base' else 2}",
                        "check=0", "reps=1", "warmup=0"]

    def timing_args(p: Dict[str, Any]) -> List[str]:
        knobs = [f"{k}={v}" for k, v in p.items() if k not in META]
        return knobs + [f"cluster={p['cluster']}", "run=0", "check=1",
                        f"reps={mine.timing_reps}", f"warmup={mine.timing_warmup}"]

    def has_timing(cfg: Any) -> bool:
        return timing_on and getattr(cfg.spec, "real_app", None) is not None and \
            dict(cfg.params)["role"] == "dsm"

    specs: Dict[str, Any] = {}
    for app in selected:
        row = TABLE[app]
        spec = pfs.Spec(
            app=app, variant=app, binary=f"real_apps/{app}.bin", base={}, cross={},
            to_args=to_args,
            kernel_filter=lambda p: f"regex:{BASE_KERNEL if p['role'] == 'base' else DSM_KERNEL}",
            build_source=HERE / f"{app}.cu", size_keys=tuple(row["sizes"][0]),
            timeout_cap=pfs.NON_MM_TIMEOUT_S, launch_count=mine.launch_cap,
        )
        spec.real_app = app  # marks the specs of this wrapper
        specs[app] = spec

    @dataclass(frozen=True)
    class RConfig(pfs.Config):
        @property
        def tag(self) -> str:  # short tag; every knob is a column of the CSVs anyway
            p = dict(self.params)
            return f"{self.app}_{p['role']}_{p['point']}_c{p['cluster']}"

    points_of: Dict[str, List[Point]] = {a: app_points(TABLE[a], mine.sweep) for a in selected}

    def real_configs(app: str) -> List[Any]:
        spec, row, out = specs[app], TABLE[app], []
        done_base = set()
        for pt in points_of[app]:
            for c in clusters:
                if "h" in pt.pid and c == 1:
                    continue  # every cluster shape is the same with one block
                key = (pt.base_pid, c) if row.get("per_cluster") else pt.base_pid
                if key not in done_base:
                    done_base.add(key)
                    params = (("role", "base"), ("point", pt.base_pid), ("cluster", c)) + \
                        tuple((k, v) for k, v in pt.knobs.items() if k != "cshape")
                    out.append(RConfig(spec, params))
                params = (("role", "dsm"), ("point", pt.pid), ("cluster", c)) + tuple(pt.knobs.items())
                out.append(RConfig(spec, params))
        return out

    original_expand = pfs.expand

    def expand(s, opts):
        return real_configs(s.app) if getattr(s, "real_app", None) else original_expand(s, opts)

    pfs.expand = expand
    pfs.SPECS = list(specs.values())
    pfs.SPECS_BY_VARIANT = {s.variant: s for s in pfs.SPECS}
    pfs.APPS = REAL_APPS
    pfs.FINAL_STATUSES = tuple(pfs.FINAL_STATUSES) + tuple(s for s in NEW_STATUSES
                                                          if s not in pfs.FINAL_STATUSES)

    # ---- the un-profiled timing run inside the dsm job ------------------------ #
    original_fingerprint = pfs.fingerprint

    def fingerprint(opts, cfg):
        fp = original_fingerprint(opts, cfg)
        if has_timing(cfg):
            extra = json.dumps({"fp": fp, "timing": timing_args(cfg.param_dict)}, sort_keys=True)
            fp = hashlib.sha256(extra.encode("utf-8")).hexdigest()[:16]
        return fp

    pfs.fingerprint = fingerprint

    original_watchdog = pfs.watchdog_extra
    pfs.watchdog_extra = lambda spec: original_watchdog(spec) + \
        (mine.timing_timeout + 30 if timing_on and getattr(spec, "real_app", None) else 0)

    class RealJob(pfs.Job):
        def script_text(self) -> str:
            text = super().script_text()
            if not has_timing(self.cfg):
                return text
            folder = pfs.sh_path(posixpath.dirname(self.binary))
            anchor = f"if cd -- {folder}; then"
            if anchor not in text:
                raise RuntimeError("profile_filtered_sweep.py job script changed; cannot add the timing run")
            gpu = shlex.quote(str(self.s.opts.gpu))
            cmd = pfs.join_cmd([self.binary, *timing_args(self.cfg.param_dict)])
            block = "\n".join([
                "# un-profiled run: real times of both versions + full-speed result check",
                f"if cd -- {folder}; then",
                f"  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} timeout -k 10 "
                f"{int(mine.timing_timeout)} {cmd} > \"$J/timing.log\" 2>&1",
                "  trc=$?",
                "else",
                "  trc=97",
                "fi",
                f"echo '#T command: {cmd.replace(chr(39), '')}' >> \"$J/output.log\"",
                "sed 's/^/#T /' \"$J/timing.log\" >> \"$J/output.log\" 2>/dev/null",
                "echo \"#T exit=$trc\" >> \"$J/output.log\"",
                "echo >> \"$J/output.log\"",
                'if [ "$trc" = 124 ] || [ "$trc" = 137 ]; then',
                "  echo '## the un-profiled run timed out (hang?): ncu skipped' >> \"$J/output.log\"",
                "  rc=124",
                f"elif cd -- {folder}; then",
            ])
            return text.replace(anchor, block, 1)

    pfs.Job = RealJob

    # ---- statuses: DSM_SKIPPED / NO_FIT / INVALID / CUDA_ERROR ---------------- #
    original_classify = pfs.classify

    def classify(log_text, rc, timed_out, report_present, export_code):
        if timed_out:
            return "TIMEOUT"
        prog = [l for l in log_text.splitlines() if not l.startswith("==") and not l.startswith("#")]
        res = parse_result(prog) or {}
        st = res.get("status")
        if st in EXPECTED_STATUSES:
            return st
        t_res, t_rc = timing_of(log_text)
        t_st = (t_res or {}).get("status")
        if st == "WRONG" or t_st == "WRONG":
            return "WRONG"
        if (st is None and (rc == 2 or any("CUDA error" in l for l in prog))) or \
                (t_res is None and t_rc == 2):
            return "CUDA_ERROR"
        if t_st in EXPECTED_STATUSES:   # e.g. the timing run's extra checks cannot run
            return t_st
        return original_classify(log_text, rc, timed_out, report_present, export_code)

    pfs.classify = classify

    original_reuse = pfs.reuse_decision

    def reuse_decision(opts, marker, fp, paths):
        if (marker and opts.retry_failed and not mine.retry_skipped
                and marker.get("status") in EXPECTED_STATUSES):
            opts = copy.copy(opts)
            opts.retry_failed = False
        return original_reuse(opts, marker, fp, paths)

    pfs.reuse_decision = reuse_decision

    # ---- pairs: every dsm job with its base job + its timing run --------------- #
    out_dir_arg = seen.output_dir or str(HERE / "NCU_real_sweep")
    if not seen.output_dir:
        rest += ["--output-dir", out_dir_arg]
    out_dir = Path(out_dir_arg).expanduser().resolve()
    if "--poll-interval" not in rest:
        rest += ["--poll-interval", "5"]

    def all_selected_configs() -> List[Any]:
        return [c for a in selected for c in real_configs(a)]

    def make_pairs(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_tag = {}
        for r in runs:
            by_tag[(r["tag"], r["kernel_base"])] = r
        cfgs = all_selected_configs()
        base_of: Dict[Tuple[Any, ...], Any] = {}
        for c in cfgs:
            p = c.param_dict
            if p["role"] == "base":
                base_of.setdefault((c.app, p["point"]), c)
                base_of[(c.app, p["point"], p["cluster"])] = c
        pairs = []
        for d in cfgs:
            p = d.param_dict
            if p["role"] != "dsm":
                continue
            bp = p["point"].split("h", 1)[0]
            b = base_of.get((d.app, bp, p["cluster"])) if TABLE[d.app].get("per_cluster") \
                else base_of.get((d.app, bp))
            if b is None:
                continue
            bm = pfs.read_marker(pfs.LocalPaths.of(out_dir, b).state) or {}
            dm = pfs.read_marker(pfs.LocalPaths.of(out_dir, d).state) or {}
            br, dr = by_tag.get((b.tag, BASE_KERNEL)), by_tag.get((d.tag, DSM_KERNEL))
            log_path = pfs.LocalPaths.of(out_dir, d).log
            try:
                t_res, t_rc = timing_of(log_path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                t_res, t_rc = None, None
            t_res = t_res or {}
            bs, ds = bm.get("status", "NOT_PROFILED"), dm.get("status", "NOT_PROFILED")
            sp = pfs._float(t_res.get("speedup"))
            tb, td = pfs._float(t_res.get("base_ms")), pfs._float(t_res.get("dsm_ms"))
            source = "timing run"
            if not timing_on or not t_res:
                tb, td = (br or {}).get("total_time_ms"), (dr or {}).get("total_time_ms")
                sp = tb / td if tb and td and tb > 0 and td > 0 else None
                source = "ncu kernel-time sums" + (f" (at most {mine.launch_cap} launches each)")
            ok = bool(bs == "OK" and ds == "OK" and sp and sp > 0 and t_res.get("status", "OK") == "OK")
            cs = int(p["cluster"])
            notes = [f"speedup from {source}"]
            if not ok:
                notes.append(f"status base={bs} dsm={ds} timing={t_res.get('status', '-')}")
            pairs.append({
                "pair_id": "", "family": f"real:{d.app}", "app": d.app,
                "config": " ".join(f"{k}={v}" for k, v in p.items() if k not in ("role",)),
                "match_quality": "exact",
                "base_variant": b.variant, "base_tag": b.tag, "base_kernel": BASE_KERNEL,
                "base_status": bs, "base_launches": (br or {}).get("launches", 0),
                "dsm_variant": d.variant, "dsm_tag": d.tag, "dsm_kernel": DSM_KERNEL,
                "dsm_status": ds, "dsm_launches": (dr or {}).get("launches", 0),
                "base_time_ms": tb, "dsm_time_ms": td, "speedup": sp if ok else None,
                "log2_speedup": math.log2(sp) if ok else None, "valid": int(ok),
                "use_for_correlation": 0, "note": "; ".join(notes),
                "cluster_size": cs, "log2_cluster_size": math.log2(cs),
                **{k: 0 for k in pfs.DESIGN_KEYS},
                "_metrics": (br or {}).get("metrics", {}), "_dsm_metrics": (dr or {}).get("metrics", {}),
                "_cfg": d, "_timing": t_res, "_timing_rc": t_rc,
                "_ncu_base_ms": (br or {}).get("total_time_ms"), "_ncu_dsm_ms": (dr or {}).get("total_time_ms"),
            })
        for i, pr in enumerate(pairs, 1):
            pr["pair_id"] = f"P{i:05d}"
        return pairs

    def build_pairs(runs, include_cluster1):
        pairs = make_pairs(runs)
        for pr in pairs:
            pr["use_for_correlation"] = int(pr["valid"] and (pr["cluster_size"] > 1 or include_cluster1))
        return pairs

    pfs.build_pairs = build_pairs

    rc = pfs.main(rest)

    # ---- real_pairs.csv ------------------------------------------------------- #
    if any(a in rest for a in ("--list", "--dry-run", "-h", "--help")) or rc == 130:
        return rc
    try:
        runs = pfs.load_runs(out_dir)
    except OSError:
        runs = []
    pairs = make_pairs(runs)
    if pairs:
        knob_cols: List[str] = []
        for pr in pairs:
            for k in pr["_cfg"].param_dict:
                if k not in META and k not in knob_cols:
                    knob_cols.append(k)
        fields = (["pair_id", "app", "category", "point", "cluster", "knobs", "base_tag", "dsm_tag",
                   "base_status", "dsm_status", "timing_status", "timing_exit", "valid", "base_ms", "dsm_ms",
                   "speedup", "log2_speedup"]
                  + [f"t_{k}" for k in RESULT_FIELDS[4:]]
                  + ["ncu_base_launches", "ncu_dsm_launches", "ncu_base_time_ms", "ncu_dsm_time_ms"]
                  + knob_cols
                  + [f"base__{m}" for m in pfs.METRIC_NAMES] + [f"dsm__{m}" for m in pfs.METRIC_NAMES])
        rows = []
        for pr in pairs:
            cfg, t = pr["_cfg"], pr["_timing"]
            p = cfg.param_dict
            row = {"pair_id": pr["pair_id"], "app": cfg.app, "category": TABLE[cfg.app]["cat"],
                   "point": p["point"], "cluster": p["cluster"],
                   "knobs": " ".join(f"{k}={v}" for k, v in p.items() if k not in META),
                   "base_tag": pr["base_tag"], "dsm_tag": pr["dsm_tag"],
                   "base_status": pr["base_status"], "dsm_status": pr["dsm_status"],
                   "timing_status": t.get("status", ""),
                   "timing_exit": "" if pr["_timing_rc"] is None else pr["_timing_rc"],
                   "valid": pr["valid"], "base_ms": pr["base_time_ms"], "dsm_ms": pr["dsm_time_ms"],
                   "speedup": pr["speedup"], "log2_speedup": pr["log2_speedup"],
                   "ncu_base_launches": pr["base_launches"], "ncu_dsm_launches": pr["dsm_launches"],
                   "ncu_base_time_ms": pr["_ncu_base_ms"], "ncu_dsm_time_ms": pr["_ncu_dsm_ms"]}
            for k in RESULT_FIELDS[4:]:
                row[f"t_{k}"] = t.get(k, "")
            for k in knob_cols:
                row[k] = p.get(k, "")
            for m in pfs.METRIC_NAMES:
                row[f"base__{m}"] = pfs._fmt(pr["_metrics"].get(m), 10)
                row[f"dsm__{m}"] = pfs._fmt(pr["_dsm_metrics"].get(m), 10)
            rows.append({k: pfs._fmt(v) for k, v in row.items()})
        pfs.write_csv(out_dir / "real_pairs.csv", fields, rows)
        n_valid = sum(1 for pr in pairs if pr["valid"])
        print(f"real pairs  : {out_dir / 'real_pairs.csv'} ({len(rows)} pairs, {n_valid} valid)")
        from collections import Counter
        st = Counter(pr["dsm_status"] for pr in pairs)
        print("dsm job statuses: " + ", ".join(f"{k} {v}" for k, v in st.most_common()))
    return rc


if __name__ == "__main__":
    sys.exit(main())
