#!/usr/bin/env python3
"""Virtual application generator for the DSM study (no extra packages needed).

A virtual application ("virtual app") is one setting of the knobs of vapp.cu.
For every virtual app vapp.bin runs two kernels on the same data:
vapp_base_<pattern> (non-DSM) and vapp_dsm_<pattern> (thread block cluster +
distributed shared memory).  This script decides WHICH virtual apps to run:

  presets   hand-made knob settings that mimic real codes: your 5 apps (mm, atm,
            histogram, fft, pathfinder) plus kernels from Rodinia, PolyBench-GPU,
            SHOC, Parboil and CUDA libraries (see PRESETS below)
  jitter    random variations around every preset (sizes, intensity, occupancy)
  lhs       Latin-hypercube samples of the whole knob space, per pattern

Commands
  python3 vapp_gen.py presets                          list the presets
  python3 vapp_gen.py sample --lhs 1000 --jitter 4     write apps.csv + batch_<c>.txt
  python3 vapp_gen.py selftest                         small batch that exercises every pattern
  python3 vapp_gen.py collect timings.csv              join vapp.bin batch output with apps.csv

Output of `sample` (default folder ./vapp_samples):
  apps.csv            one row per virtual app: id, source, pattern, every knob, and
                      analytic descriptors (shared fraction, smem, syncs ...)
  configs.csv         one row per (app, cluster size) = what gets profiled
  batch.txt           the same configurations as vapp.bin batch lines
                      (`vapp.bin batch=batch.txt reps=5 warmup=1 > timings.csv`)

The knob ranges assume the server's RTX PRO 4000 Blackwell (99 KB opt-in shared
memory per block, 24 GB); change --smem-optin / --max-bytes for other GPUs.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
PATTERNS = ("indep", "stencil", "tile", "hist", "rmw", "butterfly", "gather", "scan")

# Every knob vapp.bin understands, with vapp.bin's default.
DEFAULTS: Dict[str, int] = dict(
    tpb=256, cluster=4, blocks=256, ept=4, intensity=0, smem_extra=0, access=0, style=0,
    base_impl=0, seed=1, syncs=1, tile=1024, radius=1, steps=8, epochs=4, depth=1, op=0,
    bn=64, bk=32, gx=32, gy=32, kdim=1024, n=1 << 22, bins=4096, skew=0, table=4096,
    tx=65536, rmw_op=0, deg=8, p_local=50, p_near=30, near_w=2,
)
# Knobs that matter for each pattern (the others are left at their defaults and
# not written to the command line).  rmw uses `instances` instead of `blocks`:
# blocks = instances * cluster, so the problem stays the same for every cluster size.
PATTERN_KNOBS: Dict[str, Tuple[str, ...]] = {
    "indep": ("tpb", "blocks", "ept", "intensity", "smem_extra", "access", "syncs"),
    "stencil": ("tpb", "blocks", "intensity", "smem_extra", "style", "tile", "radius", "steps",
                "epochs", "depth", "op"),
    "tile": ("tpb", "ept", "intensity", "smem_extra", "style", "base_impl", "bn", "bk", "gx",
             "gy", "kdim"),
    "hist": ("tpb", "blocks", "intensity", "smem_extra", "base_impl", "n", "bins", "skew"),
    "rmw": ("tpb", "instances", "intensity", "smem_extra", "table", "tx", "skew", "rmw_op"),
    "butterfly": ("tpb", "blocks", "ept", "intensity", "smem_extra", "op"),
    "gather": ("tpb", "blocks", "ept", "intensity", "smem_extra", "deg", "p_local", "p_near",
               "near_w"),
    "scan": ("tpb", "blocks", "ept", "intensity", "smem_extra"),
}
ALL_KNOBS = sorted({k for ks in PATTERN_KNOBS.values() for k in ks} | {"cluster"})
DESIGN = {  # what the DSM kernel does with remote shared memory (same flags as the real pairs)
    "indep": dict(dsm_remote_read=0, dsm_remote_write=0, dsm_remote_atomic=0),
    "stencil": None,  # depends on style
    "tile": None,
    "hist": dict(dsm_remote_read=0, dsm_remote_write=0, dsm_remote_atomic=1),
    "rmw": dict(dsm_remote_read=1, dsm_remote_write=1, dsm_remote_atomic=1),
    "butterfly": dict(dsm_remote_read=1, dsm_remote_write=0, dsm_remote_atomic=0),
    "gather": dict(dsm_remote_read=1, dsm_remote_write=0, dsm_remote_atomic=0),
    "scan": dict(dsm_remote_read=1, dsm_remote_write=0, dsm_remote_atomic=0),
}


def design_flags(app: Dict[str, Any]) -> Dict[str, int]:
    d = DESIGN[app["pattern"]]
    if d is None:
        push = int(app.get("style", 0)) == 1
        d = dict(dsm_remote_read=int(not push), dsm_remote_write=int(push), dsm_remote_atomic=0)
    return dict(d)


# --------------------------------------------------------------------------- #
# Presets: knob settings that mimic real codes.
#   mimics : the real kernel it stands for
#   suite  : where that kernel comes from
#   real   : (variant, kernel) of the user's own sweep, for fidelity_check.py
#   why    : which property of the real code the knobs reproduce
# Sizes are the inputs those suites use by default where that fits the GPU.
# --------------------------------------------------------------------------- #
P = Dict[str, Any]
PRESETS: Dict[str, P] = {}


def preset(name: str, pattern: str, mimics: str, suite: str, why: str,
           real: Optional[Tuple[str, str]] = None, **knobs: int) -> None:
    PRESETS[name] = dict(pattern=pattern, mimics=mimics, suite=suite, why=why,
                         real=real, knobs=knobs)


# ---- your 5 applications ---------------------------------------------------- #
preset("btp_mm_global", "tile", "mm: matmul_global -> matmul_dsm_pull/push", "BTP (yours)",
       "64x32 output tile per 256-thread block (8 outputs/thread), K panels of 32; base = "
       "global-memory kernel like matmul_global; blocks of a cluster row share the A panel",
       real=("mm", "matmul_global"),
       tpb=256, ept=8, bn=32, bk=32, gx=64, gy=32, kdim=2048, base_impl=1, style=0)
preset("btp_mm_smem", "tile", "mm: matmul_baseline (smem tiles) -> DSM", "BTP (yours)",
       "same tile as btp_mm_global but the baseline is the shared-memory tiled kernel",
       real=("mm", "matmul_baseline"),
       tpb=256, ept=8, bn=32, bk=32, gx=64, gy=32, kdim=2048, base_impl=0, style=1)
preset("btp_histogram", "hist", "histogram: Hist_kernel -> clusterHistkernel", "BTP (yours)",
       "64 blocks x 1024 threads, 6400 bins privatised in smem, uniform input; DSM splits the "
       "bins over the cluster and updates them with remote atomics",
       real=("histogram", "Hist_kernel"),
       tpb=1024, blocks=64, n=10_000_000, bins=6400, skew=0)
preset("btp_atm", "rmw", "atm: atmKernel_globalMem -> atmKernel_clusterDistributed", "BTP (yours)",
       "one table of 1024 accounts shared by the whole grid (= one cluster), 131072 transfers "
       "with CAS retries, 1024 threads/block; DSM distributes the table like clusterDistributed",
       real=("atm", "atmKernel_globalMem"),
       tpb=1024, instances=1, table=1024, tx=131_072, rmw_op=1, skew=0)
preset("btp_fft", "butterfly", "fft: DIT_FFT_MULTIPLE_KERNEL_RELAUNCH -> KERNAL_CLUSTER", "BTP (yours)",
       "65536 points, 1024 per block: 10 stages in smem then one relaunch per far stage; DSM "
       "keeps log2(cluster) more stages on chip",
       real=("fft", "DIT_FFT_MULTIPLE_KERNEL_RELAUNCH"),
       tpb=1024, ept=1, blocks=64, op=0)
preset("btp_pathfinder", "stencil", "pathfinder: dynproc_kernel (grid) -> pathfinder-cluster",
       "BTP (yours)",
       "row-by-row min(left,up,right)+wall dynamic programming, 8192 columns, 128 rows "
       "(like the rows=128 pathfinder-batch runs), pyramid height 8 (ghost zones), radius 1; "
       "DSM swaps the 1-cell halo every row",
       real=("pathfinder-batch", "dynproc_kernel"),
       tpb=256, blocks=32, tile=256, radius=1, steps=8, epochs=16, depth=1, op=1, style=0)

# ---- Rodinia ------------------------------------------------------------------ #
preset("rodinia_hotspot", "stencil", "hotspot (thermal simulation, 5-point stencil)", "Rodinia",
       "2-D tile of 16x16 with a 16-value edge, pyramid height 2, 64 iterations",
       tpb=256, blocks=256, tile=256, radius=1, steps=2, epochs=32, depth=16, op=0, intensity=4)
preset("rodinia_srad", "stencil", "srad v2 (speckle-reducing diffusion)", "Rodinia",
       "one step per launch, wide 2-D edge, more math per cell (diffusion coefficients)",
       tpb=256, blocks=256, tile=128, radius=1, steps=1, epochs=16, depth=32, op=0, intensity=24)
preset("rodinia_kmeans", "hist", "kmeans (assign + accumulate centroids)", "Rodinia",
       "distance math per point, then updates into very few accumulators (high contention)",
       tpb=256, blocks=512, n=4_000_000, bins=64, skew=0, intensity=64)
preset("rodinia_bfs", "gather", "bfs (frontier expansion on a random graph)", "Rodinia",
       "8 neighbours per vertex, almost no locality", tpb=256, blocks=1024, ept=4, deg=8,
       p_local=3, p_near=2, near_w=4)
preset("rodinia_btree", "gather", "b+tree (findK, pointer chasing)", "Rodinia",
       "few, random, dependent-looking reads", tpb=256, blocks=512, ept=4, deg=4, p_local=10,
       p_near=10, near_w=16)
preset("rodinia_lud", "tile", "lud (blocked LU, perimeter/internal update)", "Rodinia",
       "16x16 blocks, small K panels", tpb=256, ept=1, bn=16, bk=16, gx=128, gy=128, kdim=512,
       base_impl=0, style=0)
preset("rodinia_nw", "scan", "needle (Needleman-Wunsch wavefront)", "Rodinia",
       "block-to-block dependency chain with little work per element", tpb=128, blocks=2048,
       ept=4, intensity=8)
preset("rodinia_backprop", "tile", "backprop (layer forward, weights x inputs)", "Rodinia",
       "matrix-vector-like: thin output tile, long K", tpb=256, ept=1, bn=256, bk=32, gx=32,
       gy=16, kdim=4096, base_impl=0, style=0)

# ---- PolyBench-GPU ------------------------------------------------------------- #
preset("polybench_gemm", "tile", "gemm / 2mm / 3mm", "PolyBench-GPU",
       "dense matrix product, 2048^3", tpb=256, ept=8, bn=64, bk=32, gx=32, gy=64, kdim=2048,
       base_impl=0, style=0)
preset("polybench_syrk", "tile", "syrk / syr2k", "PolyBench-GPU",
       "rank-k update: A panel reused by a whole block row", tpb=256, ept=4, bn=64, bk=16,
       gx=32, gy=128, kdim=1024, base_impl=0, style=1)
preset("polybench_gemv", "tile", "atax / bicg / mvt / gesummv (matrix-vector)", "PolyBench-GPU",
       "one output row per block row: the shared operand is only the vector",
       tpb=256, ept=1, bn=256, bk=64, gx=32, gy=1, kdim=8192, base_impl=1, style=0)
preset("polybench_jacobi1d", "stencil", "jacobi-1d", "PolyBench-GPU",
       "3-point average, temporal blocking of 8", tpb=256, blocks=512, tile=2048, radius=1,
       steps=8, epochs=8, depth=1, op=0)
preset("polybench_jacobi2d", "stencil", "jacobi-2d", "PolyBench-GPU",
       "5-point stencil, 32-wide tile edge, one step per launch", tpb=256, blocks=256, tile=64,
       radius=1, steps=1, epochs=20, depth=32, op=0)
preset("polybench_heat3d", "stencil", "heat-3d", "PolyBench-GPU",
       "7-point 3-D stencil: large halo per block (a 64-value face)", tpb=512, blocks=128,
       tile=32, radius=1, steps=1, epochs=10, depth=64, op=0, intensity=4)
preset("polybench_fdtd2d", "stencil", "fdtd-2d", "PolyBench-GPU",
       "field update with neighbour reads and light math", tpb=256, blocks=256, tile=128,
       radius=1, steps=2, epochs=10, depth=16, op=0, intensity=6)
preset("polybench_conv2d", "stencil", "2dconv / 3dconv", "PolyBench-GPU",
       "single pass (no time steps), 3x3 window", tpb=256, blocks=512, tile=64, radius=1,
       steps=1, epochs=1, depth=32, op=0, intensity=8)

# ---- SHOC ---------------------------------------------------------------------- #
preset("shoc_triad", "indep", "triad (stream)", "SHOC", "pure streaming, no reuse",
       tpb=256, blocks=1024, ept=4, intensity=2, syncs=0)
preset("shoc_reduction", "hist", "reduction (sum)", "SHOC",
       "everything folds into one accumulator per block", tpb=256, blocks=512, n=16_000_000,
       bins=16, skew=0)
preset("shoc_scan", "scan", "scan", "SHOC", "single-pass prefix sum", tpb=256, blocks=4096, ept=8)
preset("shoc_sort", "hist", "radix sort (digit counting pass)", "SHOC",
       "4-bit digits: 16 bins, privatised counting", tpb=256, blocks=256, n=8_000_000, bins=16)
preset("shoc_spmv", "gather", "spmv (ELLPACK-R, random sparsity)", "SHOC",
       "random columns, 16 per row", tpb=256, blocks=1024, ept=2, deg=16, p_local=10, p_near=10,
       near_w=8)
preset("shoc_md", "gather", "md (Lennard-Jones, neighbour lists)", "SHOC",
       "spatially sorted atoms: most neighbours are in the same or the next block, heavy math",
       tpb=256, blocks=256, ept=2, deg=32, p_local=45, p_near=45, near_w=2, intensity=32)
preset("shoc_stencil2d", "stencil", "stencil2d (9-point)", "SHOC", "one step per launch",
       tpb=256, blocks=256, tile=128, radius=1, steps=1, epochs=10, depth=16, op=0, intensity=2)
preset("shoc_fft", "butterfly", "fft (512-point radix, big batch)", "SHOC",
       "large transform done as a single long butterfly", tpb=512, ept=2, blocks=512, op=0)

# ---- Parboil ------------------------------------------------------------------- #
preset("parboil_sgemm", "tile", "sgemm (register-tiled)", "Parboil", "register tile 8 rows per thread",
       tpb=128, ept=8, bn=64, bk=16, gx=64, gy=64, kdim=1024, base_impl=0, style=1)
preset("parboil_histo", "hist", "histo (saturating histogram, very skewed input)", "Parboil",
       "most updates land in a few hot bins", tpb=512, blocks=256, n=20_000_000, bins=16384,
       skew=80)
preset("parboil_tpacf", "hist", "tpacf (angular correlation)", "Parboil",
       "expensive distance computation, then binning into ~1000 bins", tpb=256, blocks=512,
       n=4_000_000, bins=1024, intensity=96)
preset("parboil_spmv", "gather", "spmv (JDS, banded-ish matrices)", "Parboil",
       "mixed locality", tpb=256, blocks=1024, ept=2, deg=12, p_local=40, p_near=30, near_w=4)
preset("parboil_stencil", "stencil", "stencil (7-point 3-D)", "Parboil",
       "3-D stencil, face halos", tpb=512, blocks=256, tile=64, radius=1, steps=1, epochs=8,
       depth=64, op=0)
preset("parboil_lbm", "stencil", "lbm (lattice Boltzmann, D3Q19)", "Parboil",
       "19+ values per cell, heavy per-cell math", tpb=256, blocks=256, tile=64, radius=1,
       steps=1, epochs=6, depth=32, op=0, intensity=48)
preset("parboil_mriq", "indep", "mri-q", "Parboil", "compute bound, no communication",
       tpb=256, blocks=512, ept=2, intensity=512, syncs=0)
preset("parboil_cutcp", "gather", "cutcp (cutoff Coulomb potential)", "Parboil",
       "spatial bins: neighbour data from nearby blocks, heavy math", tpb=256, blocks=256, ept=4,
       deg=24, p_local=30, p_near=60, near_w=1, intensity=24)

# ---- libraries / other well-known kernels ---------------------------------------- #
preset("cub_scan", "scan", "CUB DeviceScan (decoupled look-back)", "CUDA libraries",
       "the canonical single-pass scan", tpb=512, blocks=8192, ept=8)
preset("stream_compaction", "scan", "stream compaction / select", "CUDA libraries",
       "scan + scatter, light math", tpb=256, blocks=4096, ept=4, intensity=4)
preset("bitonic_sort", "butterfly", "bitonic sort (global merge stages)", "CUDA samples",
       "compare-exchange network over 2^21 keys", tpb=512, ept=4, blocks=1024, op=1)
preset("walsh_hadamard", "butterfly", "fast Walsh-Hadamard transform", "CUDA samples",
       "2^22-point transform", tpb=1024, ept=4, blocks=1024, op=0)
preset("attention_kv", "tile", "attention: K/V tiles shared by query blocks", "FlashAttention-style",
       "head dim 128, every query block of a head reads the same K/V panels (TMA multicast)",
       tpb=128, ept=8, bn=64, bk=64, gx=64, gy=16, kdim=4096, base_impl=0, style=1)
preset("hash_insert", "rmw", "hash table insert / update", "cuCollections-style",
       "random atomic updates into a large table", tpb=256, instances=8, table=16384,
       tx=262_144, rmw_op=1, skew=0)
preset("graph_push", "rmw", "PageRank push / label propagation updates", "Gunrock-style",
       "power-law (skewed) atomic adds", tpb=256, instances=16, table=8192, tx=131_072,
       rmw_op=0, skew=50)
preset("particle_deposit", "rmw", "particle-in-cell charge deposition", "PIC codes",
       "atomic adds into a small grid, high contention", tpb=512, instances=8, table=2048,
       tx=262_144, rmw_op=0, skew=20, intensity=16)
preset("blackscholes", "indep", "BlackScholes", "CUDA samples", "embarrassingly parallel math",
       tpb=128, blocks=1024, ept=4, intensity=96, syncs=0)
preset("transpose_naive", "indep", "transpose / scattered copy", "CUDA samples",
       "uncoalesced reads, no reuse", tpb=256, blocks=1024, ept=4, access=1, syncs=0)
preset("conv1d_wide", "stencil", "1-D convolution with a wide filter", "signal processing",
       "radius 8: large halo relative to the tile", tpb=256, blocks=512, tile=512, radius=8,
       steps=1, epochs=4, depth=1, op=0, intensity=2)


# --------------------------------------------------------------------------- #
# Knob space for sampling.  Each entry maps u in [0, 1) to a value.
# --------------------------------------------------------------------------- #
def choice(*values: int) -> Callable[[float], int]:
    return lambda u: values[min(len(values) - 1, int(u * len(values)))]


def pow2(lo: int, hi: int) -> Callable[[float], int]:
    exps = list(range(int(math.log2(lo)), int(math.log2(hi)) + 1))
    return lambda u: 1 << exps[min(len(exps) - 1, int(u * len(exps)))]


def logint(lo: int, hi: int, mult: int = 1) -> Callable[[float], int]:
    def f(u: float) -> int:
        v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        return max(lo, int(round(v / mult)) * mult)
    return f


def linint(lo: int, hi: int, step: int = 1) -> Callable[[float], int]:
    return lambda u: lo + step * min((hi - lo) // step, int(u * ((hi - lo) // step + 1)))


INTENSITY = choice(0, 0, 2, 4, 8, 16, 32, 64, 128, 256)
SMEM_EXTRA = choice(0, 0, 0, 0, 8192, 16384, 32768, 49152)

SPACE: Dict[str, Dict[str, Callable[[float], int]]] = {
    "indep": dict(tpb=pow2(64, 1024), blocks=pow2(64, 4096), ept=pow2(1, 8), intensity=INTENSITY,
                  smem_extra=SMEM_EXTRA, access=choice(0, 0, 1, 2), syncs=choice(0, 1, 2, 4, 8, 16)),
    "stencil": dict(tpb=pow2(64, 1024), blocks=pow2(32, 1024), intensity=INTENSITY,
                    smem_extra=SMEM_EXTRA, style=choice(0, 1), tile=pow2(32, 4096),
                    radius=choice(1, 1, 1, 2, 2, 3, 4, 8), steps=choice(1, 1, 2, 4, 8, 16, 32),
                    epochs=choice(1, 2, 4, 8, 16), depth=pow2(1, 64), op=choice(0, 0, 1)),
    "tile": dict(tpb=pow2(64, 512), ept=pow2(1, 8), intensity=choice(0, 0, 0, 2, 8),
                 smem_extra=SMEM_EXTRA, style=choice(0, 1), base_impl=choice(0, 0, 0, 1),
                 bn=pow2(16, 256), bk=pow2(8, 64), gx=pow2(8, 128), gy=pow2(1, 128),
                 kdim=pow2(256, 8192)),
    "hist": dict(tpb=pow2(128, 1024), blocks=pow2(16, 2048), intensity=INTENSITY,
                 smem_extra=SMEM_EXTRA, base_impl=choice(0, 0, 0, 1),
                 n=logint(100_000, 100_000_000, 1000), bins=logint(16, 100_000),
                 skew=choice(0, 0, 0, 10, 30, 50, 80, 95)),
    "rmw": dict(tpb=pow2(128, 1024), instances=pow2(1, 64), intensity=choice(0, 0, 4, 16, 64),
                smem_extra=SMEM_EXTRA, table=logint(64, 50_000), tx=logint(16_384, 1_048_576),
                skew=choice(0, 0, 0, 10, 30, 60, 90), rmw_op=choice(0, 1)),
    "butterfly": dict(tpb=pow2(64, 1024), blocks=pow2(16, 1024), ept=pow2(1, 8),
                      intensity=choice(0, 0, 0, 2, 4, 8, 16), smem_extra=SMEM_EXTRA, op=choice(0, 1)),
    "gather": dict(tpb=pow2(64, 1024), blocks=pow2(64, 2048), ept=pow2(1, 8), intensity=INTENSITY,
                   smem_extra=SMEM_EXTRA, deg=choice(1, 2, 4, 8, 12, 16, 24, 32),
                   p_local=linint(0, 95, 5), p_near=linint(0, 100, 5),
                   near_w=choice(1, 1, 2, 4, 8, 16)),
    "scan": dict(tpb=pow2(64, 1024), blocks=pow2(64, 8192), ept=pow2(1, 16), intensity=INTENSITY,
                 smem_extra=SMEM_EXTRA),
}
# share of the LHS budget per pattern (the patterns where DSM has a mechanism get more)
WEIGHTS = dict(indep=0.04, stencil=0.18, tile=0.16, hist=0.14, rmw=0.12, butterfly=0.10,
               gather=0.16, scan=0.10)


# --------------------------------------------------------------------------- #
# Validity (mirrors derive() in vapp.cu) and analytic descriptors
# --------------------------------------------------------------------------- #
def is_pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def full_knobs(app: Dict[str, Any]) -> Dict[str, int]:
    k = dict(DEFAULTS)
    k.update({key: int(v) for key, v in app.items() if key in DEFAULTS or key == "instances"})
    return k


def smem_bytes(app: Dict[str, Any], c: int) -> Tuple[int, int]:
    """(base, dsm) dynamic shared memory per block in bytes, as vapp.cu computes it."""
    k = full_knobs(app)
    pat, ex = app["pattern"], k["smem_extra"]
    E = k["tpb"] * k["ept"]
    if pat == "indep" or pat == "gather":
        return E * 4 + ex, E * 4 + ex
    if pat == "stencil":
        G = k["radius"] * k["steps"]
        b = 2 * (k["tile"] + 2 * G) * k["depth"] * 4 + ex
        d = 2 * ((k["tile"] + 2 * G) if c == 1 else (k["tile"] + G + k["radius"])) * k["depth"] * 4 + ex
        return b, d
    if pat == "tile":
        bm = k["tpb"] // k["bn"] * k["ept"]
        b = (0 if k["base_impl"] == 1 else (bm * k["bk"] + k["bk"] * k["bn"]) * 4) + ex
        d = ((1 if k["style"] == 0 else 2) * bm * k["bk"] + k["bk"] * k["bn"]) * 4 + ex
        return b, d
    if pat == "hist":
        priv = k["bins"] * 4 + ex
        return priv, -(-k["bins"] // c) * 4 + ex
    if pat == "rmw":
        return ex, -(-k["table"] // c) * 4 + ex
    if pat == "butterfly":
        return 2 * E * 4 + ex, 2 * E * 4 + ex
    if pat == "scan":
        return (E + k["tpb"] + 4) * 4 + ex, (E + k["tpb"] + 4) * 4 + ex
    raise ValueError(pat)


def device_bytes(app: Dict[str, Any], c: int) -> float:
    k = full_knobs(app)
    pat = app["pattern"]
    E = k["tpb"] * k["ept"]
    if pat == "indep":
        return 8.0 * k["blocks"] * E * (k["syncs"] + 1)
    if pat == "stencil":
        nd = k["blocks"] * k["tile"] * k["depth"]
        return 16.0 * nd + (4.0 * nd * k["steps"] * k["epochs"] if k["op"] == 1 else 0)
    if pat == "tile":
        bm = k["tpb"] // k["bn"] * k["ept"]
        m, nc = k["gy"] * bm, k["gx"] * k["bn"]
        return 4.0 * (m * k["kdim"] + k["kdim"] * nc + m * nc)
    if pat == "hist":
        return 4.0 * k["n"] + 4.0 * k["bins"]
    if pat == "rmw":
        return k["instances"] * (8.0 * k["table"] + 8.0 * k["tx"])
    if pat == "butterfly":
        return 12.0 * k["blocks"] * E
    if pat == "gather":
        n = k["blocks"] * E
        return 12.0 * n + 8.0 * n * k["deg"]
    if pat == "scan":
        return 8.0 * k["blocks"] * E
    raise ValueError(pat)


def host_cost(app: Dict[str, Any]) -> float:
    """Rough CPU work of generating the inputs + reference (keeps batch runs quick)."""
    k = full_knobs(app)
    pat = app["pattern"]
    if pat == "tile":
        return 2048.0 * k["kdim"] + device_bytes(app, 1) / 4
    if pat == "stencil":
        s = k["steps"] * k["epochs"]
        return min(4e9, 64.0 * k["radius"] * s * s * k["depth"] * (2 * k["radius"] + 1 + k["intensity"]))
    if pat == "butterfly":
        n = k["blocks"] * k["tpb"] * k["ept"]
        return n * math.log2(n) * (2 + k["intensity"])
    if pat == "rmw":
        return k["instances"] * k["tx"] * 4.0
    return device_bytes(app, 1)


def est_ms(app: Dict[str, Any]) -> float:
    """Very rough baseline kernel time on a ~20 TFLOP/s, ~400 GB/s GPU (only used to keep
    every configuration short enough for ncu's ~40 replay passes)."""
    k = full_knobs(app)
    pat = app["pattern"]
    E = k["tpb"] * k["ept"]
    flops = 0.0
    if pat == "indep":
        flops = k["blocks"] * E * (k["syncs"] + 1) * (2 + k["intensity"]) * 2.0
    elif pat == "stencil":
        G = k["radius"] * k["steps"]
        cells = k["blocks"] * (k["tile"] + 2 * G) * k["depth"] * k["steps"] * k["epochs"]
        flops = cells * (2 * k["radius"] + 1 + 2 * k["intensity"]) * 2.0
    elif pat == "tile":
        bm = k["tpb"] // k["bn"] * k["ept"]
        flops = 2.0 * k["gy"] * bm * k["gx"] * k["bn"] * k["kdim"] * (6 if k["base_impl"] == 1 else 1.5)
    elif pat == "hist":
        flops = k["n"] * (8 + 2 * k["intensity"]) * (1 + k["skew"] / 25)
    elif pat == "rmw":
        flops = k["instances"] * k["tx"] * (40 + 2 * k["intensity"]) * (1 + k["rmw_op"]) * (1 + k["skew"] / 20)
    elif pat == "butterfly":
        n = k["blocks"] * E
        flops = n * math.log2(n) * (4 + 2 * k["intensity"]) * 2.0
    elif pat == "gather":
        n = k["blocks"] * E
        flops = n * k["deg"] * 16 + n * 2 * k["intensity"]
    elif pat == "scan":
        flops = k["blocks"] * E * (8 + 2 * k["intensity"])
    return 1e3 * (flops / 2e13 + device_bytes(app, 1) / 4e11)


def problems(app: Dict[str, Any], c: int, opts: argparse.Namespace) -> List[str]:
    """Why this (app, cluster) cannot run; empty list = valid."""
    k = full_knobs(app)
    pat = app["pattern"]
    bad: List[str] = []
    if not (is_pow2(k["tpb"]) and 32 <= k["tpb"] <= 1024):
        bad.append("tpb")
    if not is_pow2(k["ept"]):
        bad.append("ept")
    if c > opts.max_cluster or not is_pow2(c):
        bad.append("cluster")
    blocks = k["instances"] * c if pat == "rmw" else (k["gx"] * k["gy"] if pat == "tile" else k["blocks"])
    if pat not in ("tile", "rmw") and (blocks % c or blocks < c):
        bad.append("blocks % cluster")
    if pat == "stencil":
        if k["tile"] < 2 * k["radius"] or k["radius"] * k["steps"] > 4 * k["tile"]:
            bad.append("ghost zone too large for the tile")
    if pat == "tile":
        if k["bn"] > k["tpb"] or k["tpb"] % k["bn"] or k["ept"] > 8:
            bad.append("bn/ept")
        if k["kdim"] % k["bk"] or k["gx"] % c:
            bad.append("kdim/gx")
        bm = k["tpb"] // max(1, k["bn"]) * k["ept"]
        if bm > 512:
            bad.append("BM > 512")
    if pat == "hist" and (k["bins"] < c or k["n"] >= 2 ** 31):
        bad.append("bins/n")
    if pat == "rmw" and not (c <= k["table"] <= 65536):
        bad.append("table")
    if pat == "butterfly" and (not is_pow2(k["blocks"]) or k["tpb"] * k["ept"] < 2):
        bad.append("butterfly sizes")
    if pat == "gather" and k["p_local"] + k["p_near"] > 100:
        bad.append("p_local + p_near > 100")
    if pat == "scan" and k["tpb"] * k["ept"] > 16384:
        bad.append("scan tile")
    sb, sd = smem_bytes(app, c)
    hist_global = pat == "hist" and (k["base_impl"] == 1 or (k["base_impl"] == 0 and sb > opts.smem_optin))
    if sb > opts.smem_optin and not hist_global:
        bad.append(f"base smem {sb} B")
    if sd > opts.smem_optin:
        bad.append(f"DSM smem {sd} B")
    if device_bytes(app, c) > opts.max_bytes:
        bad.append("device memory")
    if host_cost(app) > opts.max_host_cost:
        bad.append("host reference too slow")
    if est_ms(app) > opts.max_ms:
        bad.append("kernel too long")
    return bad


def descriptors(app: Dict[str, Any], c: int) -> Dict[str, Any]:
    """Ground-truth design properties of a virtual app (known by construction).

    share_frac      fraction of a block's global-memory input that a cluster peer also
                    needs (what DSM can deduplicate)
    redundant_frac  extra work/loads the baseline does that DSM avoids (ghost zones,
                    relaunch passes), relative to the useful work
    dsm_syncs       cluster.sync() calls per DSM kernel launch
    """
    k = full_knobs(app)
    pat = app["pattern"]
    E = k["tpb"] * k["ept"]
    share = red = 0.0
    syncs = 0
    if pat == "indep":
        syncs = k["syncs"] + 1
    elif pat == "stencil":
        G = k["radius"] * k["steps"]
        share = 2.0 * G / (k["tile"] + 2 * G)
        inner = (c - 1) / c if c > 1 else 0.0
        red = 2.0 * G / k["tile"] * inner
        syncs = k["steps"] + 1
    elif pat == "tile":
        bm = k["tpb"] // k["bn"] * k["ept"]
        share = bm / (bm + k["bn"]) * ((c - 1) / c)
        np_ = k["kdim"] // k["bk"]
        syncs = (2 * -(-np_ // c)) if k["style"] == 0 else np_ + 1
    elif pat == "hist":
        share = (c - 1) / c
        syncs = 2
    elif pat == "rmw":
        share = (c - 1) / c
        syncs = 2
    elif pat == "butterfly":
        n = k["blocks"] * E
        ln, le = int(math.log2(n)), int(math.log2(E))
        far_base = ln - le
        far_dsm = max(0, ln - le - int(math.log2(c)))
        red = (far_base - far_dsm) / max(1, ln)
        share = (far_base - far_dsm) / max(1, far_base) if far_base else 0.0
        syncs = int(math.log2(c)) + (1 if c > 1 else 0)
    elif pat == "gather":
        pl, pn, w = k["p_local"], k["p_near"], k["near_w"]
        # probability that a "near" read lands inside the same cluster (cluster-aligned windows)
        near_in = 0.0
        if c > 1:
            hits = 0
            for pos in range(c):
                for off in [o for o in range(-w, w + 1) if o != 0]:
                    hits += 0 <= pos + off < c
            near_in = hits / (c * 2 * w)
        rnd_in = (c - 1) / max(1, k["blocks"])
        share = (pn * near_in + (100 - pl - pn) * rnd_in) / 100.0
        syncs = 2
    elif pat == "scan":
        share = 0.0
        red = (k["blocks"] - k["blocks"] / c) / max(1, k["blocks"])  # look-back chain shortened
        syncs = 4
    sb, sd = smem_bytes(app, c)
    return dict(share_frac=round(share, 6), redundant_frac=round(red, 6), dsm_syncs=syncs,
                smem_base=sb, smem_dsm=sd, device_mb=round(device_bytes(app, c) / 1e6, 2),
                est_ms=round(est_ms(app), 3))


def cmd_line(app: Dict[str, Any], c: int, cfg_id: str) -> List[str]:
    """vapp.bin arguments of one (app, cluster) configuration."""
    k = full_knobs(app)
    pat = app["pattern"]
    args = [f"id={cfg_id}", f"pattern={pat}", f"cluster={c}"]
    for key in PATTERN_KNOBS[pat]:
        if key == "instances":
            args.append(f"blocks={k['instances'] * c}")
        else:
            args.append(f"{key}={k[key]}")
    args.append(f"seed={k['seed']}")
    return args


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def lhs(pattern: str, count: int, rng: random.Random, opts: argparse.Namespace) -> List[Dict[str, Any]]:
    """Latin hypercube over the pattern's knobs; invalid points are re-drawn at random."""
    space = SPACE[pattern]
    keys = list(space)
    strata = {key: rng.sample(range(count), count) for key in keys}
    apps: List[Dict[str, Any]] = []
    for i in range(count):
        app: Dict[str, Any] = {"pattern": pattern}
        for key in keys:
            u = (strata[key][i] + rng.random()) / count
            app[key] = space[key](u)
        tries = 0
        while not ok_for_all(app, opts) and tries < 200:
            key = rng.choice(keys)
            app[key] = space[key](rng.random())
            tries += 1
        if ok_for_all(app, opts):
            app["seed"] = rng.randrange(1, 1 << 30)
            apps.append(app)
    return apps


def ok_for_all(app: Dict[str, Any], opts: argparse.Namespace) -> bool:
    return any(not problems(app, c, opts) for c in opts.clusters)


def jitter(name: str, base: P, count: int, rng: random.Random, opts: argparse.Namespace) -> List[Dict[str, Any]]:
    """Variants of a preset: sizes x 2^U(-1,1), intensity / smem / tpb nudged."""
    out: List[Dict[str, Any]] = []
    pat = base["pattern"]
    size_keys = {"blocks", "tile", "gx", "gy", "kdim", "n", "bins", "table", "tx", "instances"}
    for _ in range(count * 20):
        if len(out) >= count:
            break
        app: Dict[str, Any] = {"pattern": pat, **base["knobs"]}
        for key in list(app):
            if key in size_keys and rng.random() < 0.7:
                v = int(app[key])
                f = 2 ** rng.choice((-1, 0, 1)) if key in ("blocks", "gx", "gy", "kdim", "tile", "instances") \
                    else 2 ** rng.uniform(-1, 1)
                app[key] = max(1, int(round(v * f)))
        if rng.random() < 0.5:
            app["intensity"] = SPACE[pat]["intensity"](rng.random())
        if rng.random() < 0.3:
            app["smem_extra"] = SMEM_EXTRA(rng.random())
        if rng.random() < 0.3 and "tpb" in PATTERN_KNOBS[pat]:
            app["tpb"] = max(32, min(1024, int(app.get("tpb", 256)) * rng.choice((1, 2)) // rng.choice((1, 2))))
        if "style" in PATTERN_KNOBS[pat] and rng.random() < 0.3:
            app["style"] = 1 - int(app.get("style", 0))
        app["seed"] = rng.randrange(1, 1 << 30)
        if ok_for_all(app, opts):
            out.append(app)
    return out


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


APP_FIELDS = ["app", "source", "preset", "mimics", "suite", "pattern"] + ALL_KNOBS[:]


def build(opts: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(opts.seed)
    apps: List[Dict[str, Any]] = []
    if not opts.no_presets:
        for name, pr in PRESETS.items():
            if opts.patterns and pr["pattern"] not in opts.patterns:
                continue
            app = {"pattern": pr["pattern"], **pr["knobs"], "source": "preset", "preset": name,
                   "mimics": pr["mimics"], "suite": pr["suite"], "seed": 1}
            if ok_for_all(app, opts):
                apps.append(app)
            else:
                print(f"warning: preset {name} does not fit these limits: "
                      f"{problems(app, opts.clusters[0], opts)}", file=sys.stderr)
            for j in jitter(name, pr, opts.jitter, rng, opts):
                j.update(source="jitter", preset=name, mimics=pr["mimics"], suite=pr["suite"])
                apps.append(j)
    pats = opts.patterns or list(PATTERNS)
    total_w = sum(WEIGHTS[p] for p in pats)
    for pat in pats:
        n = int(round(opts.lhs * WEIGHTS[pat] / total_w))
        for a in lhs(pat, n, rng, opts):
            a.update(source="lhs", preset="", mimics="", suite="")
            apps.append(a)
    width = max(4, len(str(len(apps))))
    configs: List[Dict[str, Any]] = []
    for i, app in enumerate(apps, 1):
        app["app"] = f"V{i:0{width}d}"
        first = True
        for c in opts.clusters:
            if problems(app, c, opts):
                continue
            cid = f"{app['app']}_c{c}"
            row = {"config": cid, "app": app["app"], "pattern": app["pattern"], "cluster": c,
                   "profile_base": int(first or app["pattern"] == "rmw"),
                   "args": " ".join(cmd_line(app, c, cid)), **design_flags(app),
                   **descriptors(app, c)}
            first = False
            configs.append(row)
    return apps, configs


CONFIG_FIELDS = ["config", "app", "pattern", "cluster", "profile_base", "dsm_remote_read",
                 "dsm_remote_write", "dsm_remote_atomic", "share_frac", "redundant_frac",
                 "dsm_syncs", "smem_base", "smem_dsm", "device_mb", "est_ms", "args"]


def add_limits(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--clusters", type=int, nargs="+", default=[2, 4, 8],
                    help="cluster sizes to pair with every virtual app (default 2 4 8; add 1 for the "
                         "degenerate 1-block cluster, 16 needs --max-cluster 16)")
    ap.add_argument("--max-cluster", type=int, default=8)
    ap.add_argument("--smem-optin", type=int, default=101376,
                    help="opt-in shared memory per block in bytes (RTX PRO 4000 Blackwell: 101376; "
                         "H100: 232448)")
    ap.add_argument("--max-bytes", type=float, default=1.5e9, help="device memory per configuration")
    ap.add_argument("--max-ms", type=float, default=40.0,
                    help="rough upper limit of the baseline kernel time in ms (keeps ncu replays short)")
    ap.add_argument("--max-host-cost", type=float, default=2e9,
                    help="CPU work allowed for inputs + reference per configuration")


def cmd_sample(opts: argparse.Namespace) -> None:
    apps, configs = build(opts)
    out = opts.out
    write_csv(out / "apps.csv", APP_FIELDS, apps)
    write_csv(out / "configs.csv", CONFIG_FIELDS, configs)
    with (out / "batch.txt").open("w", encoding="utf-8") as f:
        f.write("# vapp.bin batch file written by vapp_gen.py: one virtual app x cluster size per line\n")
        for row in configs:
            f.write(row["args"] + "\n")
    by_src: Dict[str, int] = {}
    for a in apps:
        by_src[a["source"]] = by_src.get(a["source"], 0) + 1
    by_pat: Dict[str, int] = {}
    for c in configs:
        by_pat[c["pattern"]] = by_pat.get(c["pattern"], 0) + 1
    print(f"{len(apps)} virtual apps ({', '.join(f'{k} {v}' for k, v in by_src.items())}), "
          f"{len(configs)} configurations (clusters {' '.join(map(str, opts.clusters))})")
    print("configurations per pattern: " + ", ".join(f"{k} {v}" for k, v in sorted(by_pat.items())))
    print(f"wrote {out / 'apps.csv'}, {out / 'configs.csv'}, {out / 'batch.txt'}")


def cmd_presets(opts: argparse.Namespace) -> None:
    print(f"{'preset':<20} {'pattern':<10} {'suite':<22} mimics")
    for name, p in PRESETS.items():
        print(f"{name:<20} {p['pattern']:<10} {p['suite']:<22} {p['mimics']}")
    print(f"\n{len(PRESETS)} presets")


def cmd_selftest(opts: argparse.Namespace) -> None:
    """Small configurations covering every pattern, style and option, for a quick check."""
    lines: List[str] = []

    def add(**kw: Any) -> None:
        lines.append(" ".join(f"{k}={v}" for k, v in kw.items()))

    for c in (1, 2, 4, 8):
        add(id=f"indep_c{c}", pattern="indep", cluster=c, blocks=64, tpb=128, ept=2, syncs=2, access=c % 3, intensity=4)
        for st in (0, 1):
            add(id=f"stencil_s{st}_c{c}", pattern="stencil", cluster=c, blocks=32, tpb=128, tile=128, radius=2,
                steps=4, epochs=3, depth=4, op=0, style=st, intensity=2)
            add(id=f"stencil_min_s{st}_c{c}", pattern="stencil", cluster=c, blocks=16, tpb=64, tile=64, radius=1,
                steps=8, epochs=4, depth=1, op=1, style=st)
            add(id=f"tile_s{st}_c{c}", pattern="tile", cluster=c, tpb=128, ept=4, bn=32, bk=16, gx=16, gy=4,
                kdim=256, style=st, base_impl=st)
        add(id=f"tile_odd_c{c}", pattern="tile", cluster=c, tpb=64, ept=1, bn=64, bk=8, gx=16, gy=2, kdim=200 // 8 * 8)
        add(id=f"hist_c{c}", pattern="hist", cluster=c, blocks=32, tpb=256, n=200000, bins=1000, skew=30, intensity=2)
        add(id=f"hist_glob_c{c}", pattern="hist", cluster=c, blocks=32, tpb=256, n=100000, bins=50000, base_impl=0)
        add(id=f"rmw_add_c{c}", pattern="rmw", cluster=c, blocks=2 * c, tpb=256, table=1000, tx=20000, rmw_op=0, skew=20)
        add(id=f"rmw_cas_c{c}", pattern="rmw", cluster=c, blocks=c, tpb=256, table=777, tx=20000, rmw_op=1)
        add(id=f"butterfly_c{c}", pattern="butterfly", cluster=c, blocks=16, tpb=128, ept=2, op=0, intensity=2)
        add(id=f"bitonic_c{c}", pattern="butterfly", cluster=c, blocks=32, tpb=64, ept=4, op=1)
        add(id=f"gather_c{c}", pattern="gather", cluster=c, blocks=64, tpb=128, ept=2, deg=6, p_local=40,
            p_near=40, near_w=2)
        add(id=f"scan_c{c}", pattern="scan", cluster=c, blocks=256, tpb=128, ept=4, intensity=2)
    path = opts.out / "selftest.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# vapp.bin selftest: every pattern / style at cluster 1, 2, 4, 8\n" + "\n".join(lines) + "\n")
    print(f"wrote {path} ({len(lines)} configurations)")
    print(f"run on the server:  ./vapp.bin batch={path.name} reps=1 warmup=0 > selftest_out.csv")
    print("every row must have status OK and check_base/check_dsm/check_pair OK")


def cmd_collect(opts: argparse.Namespace) -> None:
    """Join vapp.bin batch CSV output with configs.csv/apps.csv -> speedups.csv."""
    cfgs = {r["config"]: r for r in csv.DictReader((opts.samples / "configs.csv").open())}
    apps = {r["app"]: r for r in csv.DictReader((opts.samples / "apps.csv").open())}
    rows = []
    for path in opts.timings:
        for r in csv.DictReader(path.open()):
            cfg = cfgs.get(r["id"])
            row = dict(r)
            if cfg:
                row.update({k: v for k, v in cfg.items() if k != "args"})
                row.update({f"knob_{k}": v for k, v in apps[cfg["app"]].items()
                            if k in ALL_KNOBS and v != ""})
                for k in ("source", "preset", "mimics", "suite"):
                    row[k] = apps[cfg["app"]][k]
            try:
                s = float(r["speedup"])
                row["log2_speedup"] = f"{math.log2(s):.6g}" if s > 0 else ""
            except (TypeError, ValueError):
                row["log2_speedup"] = ""
            rows.append(row)
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    write_csv(opts.out_file, fields, rows)
    ok = [r for r in rows if r.get("status") == "OK" and r.get("log2_speedup")]
    faster = sum(1 for r in ok if float(r["speedup"]) > 1)
    print(f"{len(rows)} rows, {len(ok)} OK, {faster} with DSM faster -> {opts.out_file}")
    by: Dict[str, List[float]] = {}
    for r in ok:
        by.setdefault(r["pattern"], []).append(float(r["speedup"]))
    for pat, v in sorted(by.items()):
        v.sort()
        print(f"  {pat:<10} n={len(v):<5} median {v[len(v) // 2]:.3f}  max {v[-1]:.3f}  "
              f"DSM faster in {sum(x > 1 for x in v)}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="write apps.csv, configs.csv and batch.txt")
    s.add_argument("--lhs", type=int, default=600, help="Latin-hypercube virtual apps (default 600)")
    s.add_argument("--jitter", type=int, default=3, help="random variants per preset (default 3)")
    s.add_argument("--no-presets", action="store_true")
    s.add_argument("--patterns", nargs="+", choices=PATTERNS)
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--out", type=Path, default=HERE / "vapp_samples")
    add_limits(s)
    sub.add_parser("presets", help="list the presets")
    t = sub.add_parser("selftest", help="write selftest.txt for vapp.bin batch mode")
    t.add_argument("--out", type=Path, default=HERE)
    c = sub.add_parser("collect", help="join vapp.bin batch output with the samples")
    c.add_argument("timings", type=Path, nargs="+")
    c.add_argument("--samples", type=Path, default=HERE / "vapp_samples")
    c.add_argument("--out-file", type=Path, default=HERE / "vapp_samples" / "speedups.csv")
    opts = ap.parse_args(argv)
    if opts.cmd == "sample":
        opts.clusters = sorted(set(opts.clusters))
        cmd_sample(opts)
    elif opts.cmd == "presets":
        cmd_presets(opts)
    elif opts.cmd == "selftest":
        cmd_selftest(opts)
    else:
        cmd_collect(opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
