#!/usr/bin/env python3
"""Profile the virtual apps with Nsight Compute, through the Filtered Test 1 sweep.

This is a thin wrapper around ../Filtered Test 1/profile_filtered_sweep.py: the
same SSH job runner, resume, verified copies, the same 100 ncu metrics and the
same correlation code.  It only adds one more "application", `vapp`, whose
configurations are the rows of vapp_samples/configs.csv (written by
`vapp_gen.py sample`).  vapp.cu is uploaded and compiled on the server
automatically (build/vapp/vapp.bin), like mm_cluster.cu.

For every virtual app the first cluster size profiles both kernels
(vapp_base_<pattern> and vapp_dsm_<pattern>); the other cluster sizes profile
only the DSM kernel, because the baseline does not depend on the cluster size
(rmw is the exception: its baseline groups blocks like the cluster, so both
kernels are profiled every time).  Every DSM run is paired with its app's
baseline run.

Examples
  python3 vapp_gen.py sample --lhs 600 --jitter 3            # once: choose the virtual apps
  python3 profile_vapp_sweep.py --list                        # what will run
  python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --vapp-source preset --match _c4$   # presets only, cluster 4
  caffeinate -i python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --vapp-limit 400
  python3 profile_vapp_sweep.py --analyze-only                # redo the CSVs

Every option of profile_filtered_sweep.py works here too (--timeout, --gpu,
--retry-failed, ...).  Extra options:
  --samples DIR          folder with configs.csv/apps.csv (default ./vapp_samples)
  --vapp-source S ...    only these sources: preset, jitter, lhs
  --vapp-patterns P ...  only these patterns
  --vapp-limit N         only the first N virtual apps (all their cluster sizes)

Output (default ./NCU_vapp_sweep): everything profile_filtered_sweep.py writes
(vapp/metrics_by_launch.csv has the 100 metrics of BOTH kernels of every run,
with every knob as a column; correlations_100_metrics.csv correlates the
baseline metrics with log2 speedup), plus

  vapp_pairs.csv   one row per (baseline, DSM) pair: knobs, analytic descriptors,
                   speedup, and the 100 metrics of the baseline (base__<metric>)
                   AND of the DSM kernel (dsm__<metric>)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
SWEEP_CANDIDATES = [HERE.parent / "Filtered Test 1" / "profile_filtered_sweep.py",
                    HERE.parent / "filtered_test_1" / "profile_filtered_sweep.py",
                    HERE / "profile_filtered_sweep.py"]

sys.path.insert(0, str(HERE))
import vapp_gen  # noqa: E402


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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


PARAM_KEYS = ["cfg", "vapp", "pattern", "cluster", "profile_base", "source", "preset"] + \
    [k for k in vapp_gen.ALL_KNOBS if k != "cluster"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--samples", type=Path, default=HERE / "vapp_samples")
    pre.add_argument("--sweep-script", type=Path)
    pre.add_argument("--vapp-source", nargs="+", choices=("preset", "jitter", "lhs"))
    pre.add_argument("--vapp-patterns", nargs="+", choices=vapp_gen.PATTERNS)
    pre.add_argument("--vapp-limit", type=int)
    mine, rest = pre.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    pfs = load_sweep_module(mine.sweep_script)

    cfg_path, app_path = mine.samples / "configs.csv", mine.samples / "apps.csv"
    if not cfg_path.is_file():
        sys.exit(f"{cfg_path} not found: run  python3 vapp_gen.py sample  first")
    apps = {r["app"]: r for r in read_csv(app_path)}
    configs = read_csv(cfg_path)
    order: List[str] = []
    for r in configs:
        if r["app"] not in order:
            order.append(r["app"])
    keep = set(order)
    if mine.vapp_source:
        keep = {a for a in keep if apps[a]["source"] in mine.vapp_source}
    if mine.vapp_patterns:
        keep = {a for a in keep if apps[a]["pattern"] in mine.vapp_patterns}
    if mine.vapp_limit:
        keep = set([a for a in order if a in keep][: mine.vapp_limit])
    configs = [r for r in configs if r["app"] in keep]
    args_of = {r["config"]: r["args"].split() for r in configs}
    by_cfg = {r["config"]: r for r in configs}

    # ---- register the vapp "application" in the sweep module ---------------- #
    base_params = {k: "" for k in PARAM_KEYS}
    spec = pfs.Spec(
        app="vapp", variant="vapp", binary="vapp/vapp.bin", base=base_params, cross={},
        to_args=lambda p: list(args_of[p["cfg"]]),
        kernel_filter=lambda p: "regex:vapp_" if str(p["profile_base"]) == "1" else "regex:vapp_dsm_",
        build_source=HERE / "vapp.cu",
        **pfs.LIMITS,
    )

    @dataclass(frozen=True)
    class VConfig(pfs.Config):
        @property
        def tag(self) -> str:  # short tags: the knobs are in the params / CSV columns anyway
            return "vapp_" + dict(self.params)["cfg"]

    def vapp_points() -> List[Any]:
        out = []
        for r in configs:
            a = apps[r["app"]]
            p = {k: "" for k in PARAM_KEYS}
            p.update(cfg=r["config"], vapp=r["app"], pattern=r["pattern"], cluster=int(r["cluster"]),
                     profile_base=int(r["profile_base"]), source=a["source"], preset=a["preset"])
            for k in vapp_gen.ALL_KNOBS:
                if k != "cluster" and a.get(k, "") != "":
                    p[k] = int(float(a[k]))
            out.append(VConfig(spec, tuple((k, p[k]) for k in PARAM_KEYS)))
        return out

    original_expand = pfs.expand

    def expand(s, opts):
        return vapp_points() if s is spec else original_expand(s, opts)

    pfs.expand = expand
    pfs.SPECS.append(spec)
    pfs.SPECS_BY_VARIANT[spec.variant] = spec
    pfs.APPS = tuple(pfs.APPS) + ("vapp",)

    # ---- pairs: every DSM run with its app's baseline run -------------------- #
    original_build_pairs = pfs.build_pairs

    def vapp_pairs(runs: List[Dict[str, Any]], include_cluster1: bool) -> List[Dict[str, Any]]:
        bases: Dict[Any, Dict[str, Any]] = {}
        for r in runs:
            if r["variant"] == "vapp" and r["kernel_base"].startswith("vapp_base_"):
                key = (r["vapp"], r["cluster"]) if r["pattern"] == "rmw" else (r["vapp"],)
                bases[key] = r
        pairs = []
        for d in runs:
            if d["variant"] != "vapp" or not d["kernel_base"].startswith("vapp_dsm_"):
                continue
            key = (d["vapp"], d["cluster"]) if d["pattern"] == "rmw" else (d["vapp"],)
            b = bases.get(key)
            if b is None:
                continue
            cs = int(float(d["cluster"]))
            tb, td = b["total_time_ms"], d["total_time_ms"]
            ok = bool(b["status"] == "OK" and d["status"] == "OK" and tb and td and tb > 0 and td > 0)
            sp = tb / td if ok else None
            cfg = by_cfg.get(d["cfg"], {})
            design = {k: int(cfg.get(k, 0) or 0) for k in ("dsm_remote_read", "dsm_remote_write",
                                                          "dsm_remote_atomic")}
            notes = []
            if not ok:
                notes.append(f"status base={b['status']} dsm={d['status']}")
            pairs.append({
                "pair_id": "", "family": f"vapp:{d['pattern']}", "app": "vapp",
                "config": f"vapp={d['vapp']} cluster={cs}", "match_quality": "exact",
                "base_variant": "vapp", "base_tag": b["tag"], "base_kernel": b["kernel_base"],
                "base_status": b["status"], "base_launches": b["launches"],
                "dsm_variant": "vapp", "dsm_tag": d["tag"], "dsm_kernel": d["kernel_base"],
                "dsm_status": d["status"], "dsm_launches": d["launches"],
                "base_time_ms": tb, "dsm_time_ms": td, "speedup": sp,
                "log2_speedup": math.log2(sp) if sp else None, "valid": int(ok),
                "use_for_correlation": int(ok and (cs > 1 or include_cluster1)),
                "note": "; ".join(notes), "cluster_size": cs, "log2_cluster_size": math.log2(cs),
                "dsm_centralized": 0, "dsm_generic_large_block": 0, **design,
                "_metrics": b["metrics"], "_dsm_metrics": d["metrics"], "_vapp": d["vapp"],
                "_cfg": d["cfg"],
            })
        return pairs

    def build_pairs(runs, include_cluster1):
        pairs = original_build_pairs([r for r in runs if r["variant"] != "vapp"], include_cluster1)
        pairs += vapp_pairs(runs, include_cluster1)
        for i, p in enumerate(pairs, 1):
            p["pair_id"] = f"P{i:05d}"
        return pairs

    pfs.build_pairs = build_pairs

    # ---- defaults: only vapp, own output folder ------------------------------ #
    if "--apps" not in rest and "--variants" not in rest:
        rest += ["--apps", "vapp"]
    if "--output-dir" not in rest:
        rest += ["--output-dir", str(HERE / "NCU_vapp_sweep")]
    rc = pfs.main(rest)

    # ---- vapp_pairs.csv: knobs + descriptors + base and DSM metrics ----------- #
    if any(a in rest for a in ("--list", "--dry-run", "-h", "--help")):
        return rc
    out_dir = Path(rest[rest.index("--output-dir") + 1]).expanduser().resolve()
    try:
        runs = pfs.load_runs(out_dir)
    except OSError:
        runs = []
    pairs = vapp_pairs(runs, include_cluster1=True)
    if pairs:
        knob_cols = [k for k in vapp_gen.ALL_KNOBS]
        desc_cols = ["share_frac", "redundant_frac", "dsm_syncs", "smem_base", "smem_dsm", "device_mb",
                     "dsm_remote_read", "dsm_remote_write", "dsm_remote_atomic"]
        fields = (["vapp", "config", "source", "preset", "mimics", "suite", "pattern", "cluster_size",
                   "base_status", "dsm_status", "valid", "base_time_ms", "dsm_time_ms", "speedup",
                   "log2_speedup"] + knob_cols + desc_cols
                  + [f"base__{m}" for m in pfs.METRIC_NAMES] + [f"dsm__{m}" for m in pfs.METRIC_NAMES])
        rows = []
        for p in pairs:
            a, c = apps.get(p["_vapp"], {}), by_cfg.get(p["_cfg"], {})
            row = {"vapp": p["_vapp"], "config": p["_cfg"], "cluster_size": p["cluster_size"],
                   **{k: p[k] for k in ("base_status", "dsm_status", "valid", "base_time_ms",
                                        "dsm_time_ms", "speedup", "log2_speedup")}}
            for k in ("source", "preset", "mimics", "suite", "pattern") + tuple(knob_cols):
                row[k] = a.get(k, "")
            row["cluster"] = p["cluster_size"]
            for k in desc_cols:
                row[k] = c.get(k, "")
            for m in pfs.METRIC_NAMES:
                row[f"base__{m}"] = pfs._fmt(p["_metrics"].get(m), 10)
                row[f"dsm__{m}"] = pfs._fmt(p["_dsm_metrics"].get(m), 10)
            rows.append({k: pfs._fmt(v) for k, v in row.items()})
        pfs.write_csv(out_dir / "vapp_pairs.csv", fields, rows)
        print(f"vapp pairs  : {out_dir / 'vapp_pairs.csv'} ({len(rows)} pairs, "
              f"{sum(1 for p in pairs if p['valid'])} valid)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
