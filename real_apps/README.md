# real_apps: DSM vs non-DSM CUDA applications

32 applications for building a dataset that compares thread block clusters with
distributed shared memory (DSM, `cluster.map_shared_rank`) against an optimised
version of the same algorithm without clusters. Every application is one
self-contained `.cu` file named after the application, and every file defines
exactly two kernels with fixed names:

| kernel | what it is |
|---|---|
| `baseline_non_dsm_kernel` | the optimised non-cluster version (shared memory, no DSM) |
| `dsm_implemented_kernel` | the same computation using thread block clusters and DSM |

All GPU work of an application goes through these two kernels. Multi-pass
algorithms (LU, Cholesky, k-means, SRAD, FFT baseline) launch the same kernel
several times with a `phase` argument, so `ncu --kernel-name` with either name
captures everything. Five of the apps (mm, atm, histogram, fft, pathfinder)
are fresh rewrites of the applications you already had; none of their code was
copied.

Status: every app passes the CPU emulator (429 of 429 runs: 143 configurations
x 3 scheduling orders) and compiles cleanly with
`nvcc -O3 -std=c++17 -arch=sm_120` (CUDA 13.5: no warnings, no register
spills, no local memory). **They have not run on a GPU yet**: the first GPU run
should start with `check=2` on small sizes (see "First GPU run" below).

## Build

```
nvcc -O3 -std=c++17 -arch=sm_120 -o mm.bin mm.cu      # one app (Blackwell sm_120)
nvcc -O3 -std=c++17 -arch=sm_90  -o mm.bin mm.cu      # Hopper
bash tools/build_all.sh                               # all apps -> bin/<app>.bin
ARCH=sm_90 JOBS=8 bash tools/build_all.sh mm fft      # some apps, other arch
```

Clusters and DSM need sm_90 or newer. Cluster size 16 is non-portable; the
harness requests it with `cudaFuncAttributeNonPortableClusterSizeAllowed` and
reports `DSM_SKIPPED` if the GPU refuses.

## Running and changing parameters

Every parameter is a `key=value` knob (`--key=value` also works; values accept
`k`, `m`, `g` suffixes = 1024, 1024^2, 1024^3, and `1e6` style numbers; all
knobs are integers, fractions are given scaled, for example `tau=600` means 0.6).

```
./jacobi2d.bin nx=8192 ny=8192 iters=64 steps=4 cluster=8
./jacobi2d.bin help                   # lists every knob with its default
DSM_ARGS="cluster=16 cshape=1" ./mm.bin m=8192
```

Knobs are applied in this order (later wins):
1. compile time: `nvcc ... -DAPP_DEFAULT_ARGS='"n=8192 cluster=8"'`
2. the `DSM_ARGS` environment variable
3. the command line

So the same binary can produce any number of test cases, and a sweep script can
either pass knobs on the command line or bake one configuration into a binary.

Knobs every app has:

| knob | default | meaning |
|---|---|---|
| `reps` | 1 | timed runs of each version (the median time is reported) |
| `warmup` | 0 | untimed runs of each version before the timed ones |
| `check` | 1 | 0 compare baseline and DSM only, 1 also the CPU reference (sampled when big), 2 full CPU reference |
| `run` | 0 | 0 both versions, 1 baseline only, 2 DSM only (useful under ncu) |
| `seed` | 1 | seed of the generated input data |
| `cluster` | 4 | blocks per cluster of the DSM kernel: 1, 2, 4, 8, 16 |
| `cshape` | 0 | (2-D/3-D apps) cluster shape: 0 as square as possible, 1 all along x, 2 all along y, 3 3-D (lavamd) |

`cluster=1` runs the DSM kernel with 1-block clusters, which is a useful
control: same code path, no sharing. The per-app knobs are listed at the end.

## Output

Each run prints the configuration, one block per version (grid, block,
cluster, shared memory, launches, occupancy, time, checks) and one
machine-readable line:

```
RESULT app=jacobi2d status=OK base_ms=1.23456 dsm_ms=0.98765 speedup=1.25000 base_launches=16 dsm_launches=16 base_smem=10368 dsm_smem=9216 cluster_dims=2x2x1 max_active_clusters=33 base_blocks_per_sm=6 nx=4096 ny=4096 ... seed=1
```

`speedup` = baseline time / DSM time. `max_active_clusters` comes from
`cudaOccupancyMaxActiveClusters`, `base_blocks_per_sm` from
`cudaOccupancyMaxActiveBlocksPerMultiprocessor`. Times are CUDA-event times of
the whole multi-launch sequence (input upload and output download excluded).

| status | exit code | meaning |
|---|---|---|
| OK | 0 | both versions ran and every check passed |
| INVALID | 1 | a knob value is not allowed; the message says why |
| (no RESULT line) | 2 | a CUDA call failed; the CUDA error is printed |
| DSM_SKIPPED | 3 | the cluster shape cannot be scheduled on this GPU (too much shared memory per cluster, size 16 not allowed, ...) |
| NO_FIT | 4 | the problem does not fit in device memory, or the baseline cannot run (shared memory) |
| WRONG | 5 | a result did not match: the output contains "✗ WRONG RESULT" |

Correct runs print "✓ OK" and never contain the words your sweep script's
WRONG_RESULT pattern looks for. Note that profile_filtered_sweep.py treats every nonzero exit
code as FAIL (profile_real_sweep.py records them by name), so DSM_SKIPPED and NO_FIT configurations show up as FAIL there;
the RESULT line still says which one it was.

## Checks

* **vs CPU reference**: every app computes the result on the CPU (double
  precision where it matters) and compares. Big problems compare a sample
  (stated in the output, e.g. "[sampled pixels]"); `check=2` forces the full
  comparison. Integer apps (game_of_life, box_blur, prefix_sum, histogram,
  kmeans, bfs, needleman_wunsch, smith_waterman, pathfinder, atm) compare
  exactly; float apps use tolerances based on the size of the terms.
* **vs baseline**: the DSM output is compared with the baseline output. Most
  apps do the arithmetic in the same order in both versions, so this is
  (near) exact. Exceptions: dot_product (float atomics), atm (the transfer
  order is nondeterministic by design; it compares the money per branch).

## Profiling notes

* `ncu --kernel-name baseline_non_dsm_kernel ./app.bin run=1 ...` and
  `ncu --kernel-name dsm_implemented_kernel ./app.bin run=2 ...` profile one
  version at a time. With the defaults `reps=1 warmup=0` each version runs once.
* Multi-launch apps (stencils with `iters/steps` launches, LU/Cholesky
  `3*n/tile-2`, NW/SW one launch per anti-diagonal, BFS one per round, k-means
  2 per iteration, ...) produce many kernel instances; the launch count is in
  the RESULT line (`base_launches`, `dsm_launches`). Use `--launch-count` or
  `--launch-skip` to limit what ncu collects, or reduce `iters`.
* The reported grid is the main launch shape; phases with other shapes (LU
  phases 0/1, the FFT radix pass) are described in each file's header.

## The applications

| category | app | what the DSM version shares | launches (both) |
|---|---|---|---|
| stencil | jacobi2d | cluster-level temporal blocking: ghost zone only at the cluster edge, 1-cell halos between blocks read from DSM every step | ceil(iters/steps) |
| stencil | jacobi3d | 7-point 2.5-D streaming; x/y halo of every plane from the neighbours' DSM (one cluster.sync per plane) | iters |
| stencil | wave_fd | 2nd-order wave equation, radius 1..4 high-order FD (2 fields), cluster temporal blocking | ceil(iters/steps) |
| stencil | game_of_life | Conway (uint8, periodic), cluster temporal blocking | ceil(iters/steps) |
| stencil | hotspot | Rodinia hotspot (temperature + power), cluster temporal blocking | ceil(iters/steps) |
| stencil | srad | Rodinia SRAD: reduction through DSM (one atomic per cluster) + 2-pass stencil with DSM halos | 2 per iteration |
| stencil | lbm_d2q9 | D2Q9 lattice Boltzmann (9 fields, periodic), cluster temporal blocking | ceil(iters/steps) |
| stencil | shallow_water | shallow-water equations, Lax-Friedrichs (3 fields), cluster temporal blocking | ceil(iters/steps) |
| filter | gaussian_blur | RGBA separable Gaussian; halo pixels copied from peers' tiles | 1 |
| filter | box_blur | 8-bit integer box filter; halo from peers | 1 |
| filter | sobel | Sobel 3x3 / 5x5 gradient magnitude; halo from peers | 1 |
| filter | laplacian | high-order Laplacian (radius 1..8); halo from peers | 1 |
| filter | conv2d | general KxK convolution; halo from peers | 1 |
| filter | separable_conv | row pass only on own rows, column pass reads row-filtered rows of the blocks above/below | 1 |
| tile | transpose | cluster writes C-tile-wide rows (control: no data reuse) | 1 |
| tile | lu_decomp | blocked LU: diagonal tile shared in the panel phase, L/U tiles shared across cluster rows/columns in the update | 3*n/tile - 2 |
| tile | cholesky | blocked Cholesky: same sharing as LU, clusters above the diagonal exit | 3*n/tile - 2 |
| tile | mm | SGEMM: A tile shared along cluster rows, B tile along cluster columns (software multicast) | 1 |
| reduction | dot_product | partials summed in rank 0's shared memory, plain store instead of atomics | 1 |
| reduction | prefix_sum | decoupled look-back per cluster instead of per block (C times shorter chain) | 1 |
| reduction | stats_reduce | per-segment mean/var/min/max merged in DSM instead of "last block done" | 1 |
| reduction | kmeans | centroid sums distributed over the cluster (DSM atomics), C times fewer global atomics | 2 per iteration |
| reduction | histogram | bins distributed over the cluster (DSM atomics), C times more bins on chip | 1 |
| DP | needleman_wunsch | C x C super-tiles: wavefront inside the cluster, row above from rank r-1's DSM | 2*ceil(nt/C) - 1 vs 2*nt - 1 |
| DP | smith_waterman | same with affine gaps (H, E, F) and best score | 2*ceil(nt/C) - 1 vs 2*nt - 1 |
| DP | pathfinder | Rodinia pathfinder: edge cells exchanged through DSM every row, ghost zone only at the cluster edge | ceil((rows-1)/ph) |
| particle | nbody | all-pairs: each round's body tile loaded 1/C per block, rest copied from peers | iters |
| particle | lavamd | Rodinia lavaMD: neighbour boxes inside the 3-D cluster copied from peers | 1 |
| graph | bfs | region-local async BFS: the region is the whole cluster, edges between its blocks relaxed with DSM atomics | rounds (data dependent) |
| graph | spmv | CSR SpMV: one x window per cluster split over the blocks, entries gathered from the owner's DSM | 1 |
| sync | atm | bank transfers with two locks: accounts and locks in the cluster's DSM instead of global memory | 1 |
| signal | fft | n = C x P: radix-C step and output transpose through DSM, one launch instead of two | 1 vs 2 |

## Caveats

* **Not yet run on a GPU.** The emulator checks the logic (all syncs,
  every DSM access while the target block is alive, results), not performance
  or GPU memory-model subtleties.
* **transpose** has no data reuse between blocks; it is a control point where
  DSM is not expected to help.
* **separable_conv** clusters are stacked along y only (`cluster` blocks tall).
* **srad** requires `steps=1` (its reduction is global every iteration).
* **bfs** and **spmv** need locality to benefit: bfs numbers the grid in Z-order
  and adds `rewire` random long-range edges per million vertices; spmv puts
  entries within `band` of the diagonal (plus `far` per million anywhere). With
  many random edges/entries the DSM regions stop helping. bfs launch counts are
  data dependent (rounds until no change).
* **lu_decomp / cholesky** do no pivoting (the inputs are diagonally dominant /
  SPD); `tile/by` must be <= 16 (register accumulators).
* **kmeans** uses integer-valued features (0..255) and integer centroids so
  every result is exact and order independent; that keeps the check exact.
* **atm** results are nondeterministic by design (lock order); the check
  replays the accepted transfers.
* **fft** sizes are powers of 2; `bx <= 512`.
* Some knob combinations are rejected with a clear INVALID message (for
  example tile sizes that are not multiples of the cluster shape).

## First GPU run

1. Build everything: `bash tools/build_all.sh`.
2. Smoke test with full checks on small sizes, e.g.
   `./bin/jacobi2d.bin nx=512 ny=512 iters=8 check=2`, for every app (the
   emulator test lines in `tools/emu_tests.txt` are good small configurations).
3. Then the default sizes with `check=1`, then the sweep.

## Running on the GPU server from the Mac (self-test + ncu sweep)

Two scripts in this folder drive the server over SSH, like the Synthetic DSM
ones (`remote_selftest.sh`, `profile_vapp_sweep.py`). This folder must sit
next to `Filtered Test 1` (the sweep imports its `profile_filtered_sweep.py`).

```
bash remote_selftest.sh jeevan@10.10.68.102            # build all 32 apps on the server + 144 small check=2 runs
bash remote_selftest.sh jeevan@10.10.68.102 defaults   # + every app once at its default size (prints speedups)
python3 profile_real_sweep.py --list                    # what the sweep will run
python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --app-limit 1 --sweep preset --no-correlations
caffeinate -i python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --sweep preset --no-correlations   # 178 jobs
caffeinate -i python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --no-correlations                  # 1068 jobs
python3 profile_real_sweep.py --remote jeevan@10.10.68.102 --retry-failed --no-correlations
```

`remote_selftest.sh` compiles every app with CUDA 13 (sm_120), runs the lines
of `tools/emu_tests.txt` with `check=2`, copies `selftest_gpu.csv` and
`selftest_logs/` back and ends with `SELF-TEST PASSED`. It also installs the
binaries in `~/cuda/btp_apps/Application Codes/build/real_apps/`, where the
sweep looks for them (the sweep recompiles an app only if its `.cu` changed).

`profile_real_sweep.py` sweeps, per app, 3 problem sizes x 2 values of one more
knob (`APP_TABLE` at the top of the script) x cluster sizes 1, 2, 4, 8. Every
(point, cluster) is two ncu jobs, `run=1` with `--kernel-name
baseline_non_dsm_kernel` and `run=2` with `--kernel-name dsm_implemented_kernel`
(the baseline job runs once per point when the baseline does not depend on the
cluster size). The DSM job first runs the program once without ncu (`run=0
check=1 reps=5 warmup=1`): its RESULT line gives the real speedup. Statuses
DSM_SKIPPED, NO_FIT, INVALID and CUDA_ERROR are recorded as such (not FAIL);
`--retry-failed` does not retry the first three (`--retry-skipped` does).
Results: `NCU_real_sweep/real_pairs.csv` (one row per app, point and cluster:
knobs, statuses, timing-run RESULT fields, 100 baseline + 100 DSM metrics) and
the usual per-app CSVs of `profile_filtered_sweep.py`. The script's docstring
(`python3 profile_real_sweep.py -h`) lists every option.

## Testing without a GPU (CPU emulator)

`emu/dsm_emu.h` runs the CUDA code on the CPU (threads are fibers, clusters
and DSM are emulated, shared memory is poisoned when a block exits so late DSM
reads are caught, deadlocks are reported). It is only used when compiling with
`-DDSM_EMU`:

```
python3 tools/emu_test.py                 # every line of tools/emu_tests.txt, 3 scheduling orders
python3 tools/emu_test.py mm fft          # some apps
g++ -std=c++17 -O2 -x c++ -DDSM_EMU -I. mm.cu -o mm_emu && ./mm_emu m=256 n=256 k=64 tile=64
```

`DSM_EMU_ORDER=1|2|3` picks random, lowest-rank-first or highest-rank-first
scheduling (orders 2 and 3 expose missing cluster.sync calls).

## Maintaining the shared code

The harness (argument parsing, launches, timing, checks, RESULT line) and the
stencil / filter frameworks are pasted into each file between marker lines
(`// ===== BEGIN COMMON HARNESS =====` ...), so every `.cu` compiles on its
own. Edit `tools/harness.inc`, `tools/stencil2d.inc` or `tools/filter2d.inc`,
then run `python3 tools/sync_harness.py` (`--check` only reports differences).

## Per-app knobs

### atm
bank transfers with two-account locks (global vs DSM accounts)

| knob | default | meaning |
|---|---|---|
| `accounts` | 8192 | accounts per branch |
| `branches` | 132 | independent branches (one cluster each) |
| `tx` | 65536 | transfers per branch |
| `hot` | 0 | percent of transfers that use one of the 8 hottest accounts |
| `bx` | 256 | threads per block (multiple of 32) |
| `dist` | 1 | DSM layout: 1 accounts spread over the cluster, 0 all in rank 0 |
| `cluster` | 4 | blocks per branch = blocks per cluster (1, 2, 4, 8, 16) |

### bfs
BFS distances, region-local asynchronous relaxation (grid + shortcuts)

| knob | default | meaning |
|---|---|---|
| `side` | 2048 | grid side (power of 2): side^2 vertices |
| `rewire` | 100 | long-range edges per million vertices (probability x 1e6) |
| `vb` | 1024 | vertices per block (region of the baseline) |
| `bx` | 256 | threads per block (multiple of 32) |
| `src` | 0 | source vertex (grid index y*side + x) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### box_blur
box (mean) filter of an 8-bit image, integer separable sums

| knob | default | meaning |
|---|---|---|
| `nx` | 8192 | image width |
| `ny` | 8192 | image height |
| `radius` | 12 | filter radius 1..32 (window 2*radius+1) |
| `tile_x` | 32 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### cholesky
blocked Cholesky factorisation (POTRF/TRSM/SYRK tiles)

| knob | default | meaning |
|---|---|---|
| `n` | 4096 | matrix size (multiple of tile) |
| `tile` | 32 | tile size = threads per block in x (16, 32 or 64) |
| `by` | 8 | threads per block in y (tile*by multiple of 32, <= 1024) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | phase-2 cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### conv2d
2-D convolution with a K x K filter (K = 2*radius+1)

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | image width |
| `ny` | 4096 | image height |
| `radius` | 3 | filter radius 1..8 (K = 2*radius+1) |
| `tile_x` | 32 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### dot_product
batched dot products (block reduction + cross-block combine)

| knob | default | meaning |
|---|---|---|
| `n` | 1048576 | length of every vector |
| `batch` | 64 | number of independent dot products |
| `bx` | 256 | threads per block (multiple of 32) |
| `split` | 0 | blocks per vector (0 = cluster); a multiple of cluster |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### fft
batched complex FFT, n = cluster x per-block FFT size

| knob | default | meaning |
|---|---|---|
| `n` | 16384 | FFT size (power of 2) |
| `batch` | 1024 | number of transforms |
| `bx` | 256 | threads per block (multiple of 32, <= 512) |
| `cluster` | 4 | blocks per transform = blocks per cluster (1, 2, 4, 8, 16) |

### game_of_life
Conway's Game of Life on a torus, temporal blocking

| knob | default | meaning |
|---|---|---|
| `nx` | 8192 | grid width in cells |
| `ny` | 8192 | grid height in cells |
| `iters` | 64 | generations in total |
| `steps` | 8 | generations per launch (ghost zone = steps cells) |
| `tile_x` | 128 | cells per block in x |
| `tile_y` | 32 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `density` | 30 | percentage of live cells at the start |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### gaussian_blur
separable Gaussian blur of an RGBA8 image

| knob | default | meaning |
|---|---|---|
| `nx` | 7680 | image width |
| `ny` | 4320 | image height |
| `radius` | 8 | filter radius 1..16 (sigma = radius/2) |
| `tile_x` | 32 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### histogram
privatised histogram (shared vs distributed shared bins)

| knob | default | meaning |
|---|---|---|
| `n` | 67108864 | number of keys |
| `bins` | 4096 | number of bins |
| `skew` | 0 | 0 uniform keys, s > 0: key = bins * u^(1 + s/10) (hot low bins) |
| `bx` | 512 | threads per block (multiple of 32) |
| `grid` | 0 | blocks (0 = fill the GPU; rounded up to cluster) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### hotspot
Rodinia HotSpot thermal simulation (pyramid temporal blocking)

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | chip grid columns |
| `ny` | 4096 | chip grid rows |
| `iters` | 60 | time steps in total |
| `steps` | 4 | time steps per launch (pyramid height) |
| `tile_x` | 64 | cells per block in x |
| `tile_y` | 32 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### jacobi2d
2-D Jacobi 5-point relaxation with temporal blocking

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | grid width in cells |
| `ny` | 4096 | grid height in cells |
| `iters` | 64 | time steps in total |
| `steps` | 4 | time steps per launch (ghost zone = steps cells) |
| `tile_x` | 64 | cells per block in x |
| `tile_y` | 32 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### jacobi3d
3-D Jacobi 7-point relaxation, 2.5-D streaming blocks

| knob | default | meaning |
|---|---|---|
| `nx` | 512 | grid size in x |
| `ny` | 512 | grid size in y |
| `nz` | 512 | grid size in z |
| `iters` | 8 | time steps (one launch each) |
| `bx` | 32 | threads (= cells) per block in x |
| `by` | 8 | threads (= cells) per block in y |
| `zchunk` | 64 | planes streamed by one block (grid z = nz / zchunk) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### kmeans
k-means clustering (Lloyd, privatised centroid sums)

| knob | default | meaning |
|---|---|---|
| `n` | 1048576 | number of points |
| `d` | 34 | features per point (1..256) |
| `k` | 16 | number of clusters (1..1024) |
| `iters` | 10 | k-means iterations |
| `bx` | 256 | threads per block (multiple of 32) |
| `grid` | 0 | blocks for the assign phase (0 = fill the GPU; rounded up to cluster) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### laplacian
high-order 2-D Laplacian operator (star stencil, radius 1..8)

| knob | default | meaning |
|---|---|---|
| `nx` | 8192 | grid width |
| `ny` | 8192 | grid height |
| `radius` | 4 | stencil radius 1..8 (order 2*radius) |
| `tile_x` | 32 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### lavamd
Rodinia lavaMD particle potential (27-box neighbourhoods)

| knob | default | meaning |
|---|---|---|
| `boxes` | 16 | boxes per dimension (boxes^3 boxes) |
| `ppb` | 100 | particles per box (Rodinia: 100) |
| `bx` | 128 | threads per block (multiple of 32) |
| `alpha` | 500 | alpha of the potential x1000 (500 = 0.5, as in Rodinia) |
| `cluster` | 8 | blocks (boxes) per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 3 | cluster shape: 3 3-D (2x1x1, 2x2x1, 2x2x2, 4x2x2), 0 2-D, 1 x, 2 y |

### lbm_d2q9
Lattice Boltzmann D2Q9 BGK, fused stream+collide, temporal blocking

| knob | default | meaning |
|---|---|---|
| `nx` | 2048 | lattice width |
| `ny` | 2048 | lattice height |
| `iters` | 32 | time steps in total |
| `steps` | 2 | time steps per launch (ghost zone = steps cells) |
| `tile_x` | 32 | cells per block in x |
| `tile_y` | 16 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `tau` | 600 | relaxation time x1000 (600 = 0.6) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### lu_decomp
blocked LU decomposition without pivoting (Rodinia lud)

| knob | default | meaning |
|---|---|---|
| `n` | 4096 | matrix size (multiple of tile) |
| `tile` | 32 | tile size = threads per block in x (16, 32 or 64) |
| `by` | 8 | threads per block in y (tile*by multiple of 32, <= 1024) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | phase-2 cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### mm
SGEMM C = A*B, register-tiled, A/B tiles shared over the cluster

| knob | default | meaning |
|---|---|---|
| `m` | 4096 | rows of A and C (multiple of tile) |
| `n` | 4096 | columns of B and C (multiple of tile) |
| `k` | 4096 | columns of A = rows of B (multiple of bk) |
| `tile` | 128 | C tile per block: 64 (4x4 per thread) or 128 (8x8 per thread) |
| `bk` | 16 | K step (8, 16 or 32) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x1, 2x2, 4x2, 4x4), 1 along x (n), 2 along y (m) |

### nbody
all-pairs gravitational n-body (shared-memory tiles)

| knob | default | meaning |
|---|---|---|
| `n` | 65536 | number of bodies |
| `iters` | 4 | time steps (one launch each) |
| `bx` | 256 | threads per block (multiple of 32) |
| `tile` | 1024 | bodies per shared-memory round (multiple of bx and of cluster) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### needleman_wunsch
Needleman-Wunsch alignment matrix (tiled wavefront, Rodinia nw)

| knob | default | meaning |
|---|---|---|
| `n` | 8192 | sequence length (multiple of tile) |
| `tile` | 32 | tile size = threads per block (16, 32 or 64) |
| `pen` | 10 | gap penalty |
| `cluster` | 4 | blocks per cluster = super-tile size in tiles (1, 2, 4, 8, 16) |

### pathfinder
Rodinia pathfinder DP (pyramid vs DSM edge exchange)

| knob | default | meaning |
|---|---|---|
| `cols` | 262144 | columns |
| `rows` | 512 | rows |
| `ph` | 20 | pyramid height: rows per launch |
| `bx` | 256 | threads per block = columns per block (multiple of 32) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### prefix_sum
single-pass inclusive scan (decoupled look-back)

| knob | default | meaning |
|---|---|---|
| `n` | 67108864 | number of uint32 items |
| `bx` | 256 | threads per block (multiple of 32) |
| `ipt` | 8 | items per thread (1..16; tile = bx*ipt items) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### separable_conv
separable 2-D convolution, fused row+column passes

| knob | default | meaning |
|---|---|---|
| `nx` | 8192 | image width |
| `ny` | 8192 | image height |
| `radius` | 8 | filter radius 1..32 |
| `tile_x` | 64 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster, stacked along y (1, 2, 4, 8, 16) |

### shallow_water
2-D shallow-water equations, Lax-Friedrichs, temporal blocking

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | grid width in cells |
| `ny` | 4096 | grid height in cells |
| `iters` | 40 | time steps in total |
| `steps` | 4 | time steps per launch (ghost zone = steps cells) |
| `tile_x` | 64 | cells per block in x |
| `tile_y` | 16 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### smith_waterman
Smith-Waterman local alignment, affine gaps (tiled wavefront)

| knob | default | meaning |
|---|---|---|
| `n` | 8192 | sequence length (multiple of tile) |
| `tile` | 32 | tile size = threads per block (16, 32 or 64) |
| `open` | 11 | gap open penalty (first gap position) |
| `ext` | 1 | gap extension penalty |
| `cluster` | 4 | blocks per cluster = super-tile size in tiles (1, 2, 4, 8, 16) |

### sobel
Sobel gradient magnitude (3x3 or 5x5) of an 8-bit image

| knob | default | meaning |
|---|---|---|
| `nx` | 8192 | image width |
| `ny` | 8192 | image height |
| `ksize` | 3 | operator size: 3 or 5 |
| `tile_x` | 32 | pixels per block in x |
| `tile_y` | 16 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### spmv
CSR sparse matrix-vector product, x window in (distributed) shared memory

| knob | default | meaning |
|---|---|---|
| `n` | 2097152 | rows = columns |
| `nnz` | 16 | entries per row (before removing duplicates) |
| `band` | 2048 | half bandwidth of the local entries |
| `far` | 10000 | entries per million that go anywhere in the row |
| `rpb` | 1024 | rows per block |
| `bx` | 256 | threads per block (multiple of 32) |
| `tpr` | 4 | threads per row (1, 2, 4, 8, 16, 32) |
| `halo` | -1 | x window halo on each side (-1 = band) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |

### srad
Rodinia SRAD v2 anisotropic diffusion (reduction + 2-stage stencil per iteration)

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | image width |
| `ny` | 4096 | image height |
| `iters` | 20 | SRAD iterations |
| `steps` | 1 | iterations per launch: must be 1 (every iteration needs a global reduction) |
| `tile_x` | 64 | pixels per block in x |
| `tile_y` | 32 | pixels per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `lambda` | 500 | diffusion rate x1000 (500 = 0.5, as in Rodinia) |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

### stats_reduce
segmented mean/variance/min/max (one pass, cross-block merge)

| knob | default | meaning |
|---|---|---|
| `nseg` | 4096 | number of segments |
| `len` | 16384 | floats per segment |
| `bx` | 256 | threads per block (multiple of 32) |
| `cluster` | 4 | blocks per segment = blocks per cluster (1, 2, 4, 8, 16) |

### transpose
out-of-place tiled matrix transpose

| knob | default | meaning |
|---|---|---|
| `rows` | 8192 | rows of A |
| `cols` | 8192 | columns of A |
| `tile` | 32 | tile size (threads per block in x = tile) |
| `by` | 8 | threads per block in y (each thread moves tile/by elements) |
| `cluster` | 4 | blocks per cluster, a column of tiles of A (1..16, <= tile) |

### wave_fd
2-D acoustic wave equation, high-order finite differences, temporal blocking

| knob | default | meaning |
|---|---|---|
| `nx` | 4096 | grid width in cells |
| `ny` | 4096 | grid height in cells |
| `iters` | 32 | time steps in total |
| `steps` | 2 | time steps per launch (ghost zone = radius*steps cells) |
| `radius` | 4 | stencil radius 1..4 (spatial order 2*radius) |
| `tile_x` | 64 | cells per block in x |
| `tile_y` | 32 | cells per block in y |
| `bx` | 32 | threads per block in x |
| `by` | 8 | threads per block in y |
| `cluster` | 4 | blocks per cluster for the DSM kernel (1, 2, 4, 8, 16) |
| `cshape` | 0 | cluster shape: 0 2-D (2x2, 4x2, ...), 1 along x, 2 along y |

