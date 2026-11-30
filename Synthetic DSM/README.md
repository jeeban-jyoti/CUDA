# Synthetic DSM: a virtual application generator

You have five real apps (mm, atm, histogram, fft, pathfinder), and that is too few
points to correlate NCU metrics with DSM speedup or to train a model. This folder
makes as many **virtual applications** as you need. Each one is a setting of about
a dozen knobs. For every virtual app, `vapp.bin` runs **two kernels on the same
input**:

* `vapp_base_<pattern>`: the non-DSM version (plain blocks, global memory, normal smem)
* `vapp_dsm_<pattern>`: the DSM version (thread block clusters, `cluster.map_shared_rank`, `cluster.sync()`)

Both are checked against a CPU reference and against each other, so a speedup is
only reported when both versions compute the same answer.

| File | What it is |
|---|---|
| `vapp.cu` | The CUDA program: 8 communication patterns × {base, DSM} kernels, plus checks, timing and batch mode |
| `vapp_gen.py` | Chooses which virtual apps to run: 49 presets, jitter around them, and a Latin-hypercube sampler. Needs no extra packages |
| `profile_vapp_sweep.py` | Runs the virtual apps through your existing 100-metric NCU sweep (`Filtered Test 1/profile_filtered_sweep.py`) |
| `analyze_vapp.py` | Correlations, fidelity of the presets against your real kernels, and train-on-synthetic / test-on-real |
| `vapp_emu.h` | A small CPU emulation of CUDA, used to test the kernels without a GPU |
| `selftest.txt` | 64 small configurations that exercise every pattern and option |
| `remote_selftest.sh` | Runs the self-test (and optionally a quick timing of all configs) on the server from your Mac |
| `vapp_samples/` | A ready-made sample: 1196 virtual apps and 3570 (app, cluster size) configurations |

This folder must sit next to `Filtered Test 1` (as `BTP Cuda/Synthetic DSM/`),
because the sweep and the analysis import from there.

---

## 1. The 8 patterns

Each pattern is a way that blocks share data. That way is what decides whether DSM helps.

| Pattern | Non-DSM kernel | DSM kernel | Real codes it stands for |
|---|---|---|---|
| `indep` | Independent blocks with `__syncthreads` | The same, with `cluster.sync()` at the sync points | Control group: measures the pure cost of clusters (stream, BlackScholes, MRI-Q) |
| `stencil` | Each block reloads a ghost zone of `radius*steps` cells per launch | Ghost zones only at cluster edges; halos are exchanged in DSM by **pull** (remote reads) or **push** (remote writes) | pathfinder, hotspot, srad, jacobi, heat-3d, fdtd, lbm, convolutions |
| `tile` | GEMM with smem tiles (`base_impl=0`) or straight from global (`base_impl=1`) | Blocks of a cluster share the A panel. **pull** reads the neighbours' A panels; **push** multicasts rows into double-buffered tiles | your mm, sgemm, gemm/syrk/gemv, lud, backprop, attention K/V |
| `hist` | Privatised smem histogram, or global atomics when the bins don't fit | The bins are split over the cluster and updated with remote smem atomics | your histogram, kmeans, Parboil histo/tpacf, radix-sort counting, reductions |
| `rmw` | Read-modify-write transactions on a table in global memory | The table is distributed over the cluster (entry `e` lives in block `e % C`, slot `e / C`), like your atm | your atm, hash insert, PageRank push, particle deposition |
| `butterfly` | `log2(E)` stages in smem, then one relaunch per far stage | All `log2(E*C)` stages stay on chip in DSM | your fft, SHOC fft, bitonic sort, Walsh-Hadamard |
| `gather` | ELL SpMV whose columns come from global memory | Columns inside the cluster are read from remote smem | spmv, bfs, b+tree, md, cutcp |
| `scan` | Decoupled look-back between all blocks | Prefix inside the cluster through DSM, then look-back only between clusters | CUB scan, stream compaction, needle (wavefront) |

## 2. The knobs

`vapp.bin help` lists all of them with defaults. The main ones are:

| Knob | Meaning |
|---|---|
| `cluster` | Blocks per cluster for the DSM kernel (1, 2, 4, 8; 16 is skipped on your GPU) |
| `tpb`, `blocks`, `ept` | Threads per block, grid size, elements per thread (problem size) |
| `intensity` | Extra dependent FMAs per element (arithmetic intensity) |
| `smem_extra` | Extra smem per block, to lower occupancy |
| `style` | stencil/tile DSM style: 0 pull (remote reads), 1 push (remote writes) |
| `base_impl` | tile: 0 smem baseline, 1 global-memory baseline. hist: 0 auto, 1 global atomics, 2 smem |
| `access` | indep: 0 coalesced, 1 strided, 2 scattered (access regularity) |
| `syncs` | indep: number of sync points (sync frequency) |
| `tile`, `radius`, `steps`, `epochs`, `depth`, `op` | stencil: cells per block, radius, time steps per launch, launches, values per cell (halo volume), 0 average / 1 min+wall (pathfinder) |
| `bn`, `bk`, `gx`, `gy`, `kdim` | tile: tile width, K panel, grid, K |
| `n`, `bins`, `skew` | hist: inputs, bins, % of updates that hit 32 hot bins (atomic contention) |
| `instances`, `table`, `tx`, `rmw_op` | rmw: independent tables, entries per table, transactions, 0 atomicAdd / 1 CAS loop |
| `deg`, `p_local`, `p_near`, `near_w` | gather: nonzeros per row, % local, % near (within `near_w` blocks), the rest random |

`vapp_gen.py` also writes **analytic descriptors** for each app to `apps.csv`. They are
the shared-data fraction, redundant-load fraction, DSM syncs, smem of each kernel,
device memory and estimated time. You can correlate them with speedup just like the NCU metrics.

## 3. The presets (49)

`python3 vapp_gen.py presets` prints the full table.

* **Your apps (6):** `btp_mm_global`, `btp_mm_smem`, `btp_histogram`, `btp_atm`, `btp_fft`, `btp_pathfinder`
* **Rodinia:** hotspot, srad, kmeans, bfs, b+tree, lud, nw, backprop
* **PolyBench-GPU:** gemm, syrk, gemv, jacobi-1d, jacobi-2d, heat-3d, fdtd-2d, conv2d
* **SHOC:** triad, reduction, scan, sort, spmv, md, stencil2d, fft
* **Parboil:** sgemm, histo, tpacf, spmv, stencil, lbm, mri-q, cutcp
* **Libraries and others:** CUB scan, stream compaction, bitonic sort, Walsh-Hadamard, attention K/V,
  hash insert, graph push, particle deposit, BlackScholes, naive transpose, wide 1-D convolution

Each of your apps' presets names the real kernel it imitates. `analyze_vapp.py fidelity` checks how close it really is.

---

## 4. Workflow (everything GPU-side runs on the server, driven from your Mac)

Nothing needs nvcc or a GPU on the Mac. Each script uploads `vapp.cu` over ssh,
compiles it on the server with `/usr/local/cuda/bin/nvcc -arch=sm_120`, runs it on
GPU 1, copies the results back to this folder and deletes them on the server.

**Step 1. Self-test on the GPU (about a minute). Do this first.**
```bash
cd ~/Desktop/Study/BTP\ Cuda/Synthetic\ DSM
bash remote_selftest.sh jeevan@10.10.68.102
```
It ends with `SELF-TEST PASSED` or prints the bad rows (`WRONG`/`ERROR`). Send me those rows.
Results: `selftest_gpu.csv`.

**Step 2. Sample the virtual apps** (already done in `vapp_samples/`; re-run only to change the mix).
```bash
python3 vapp_gen.py sample                      # 49 presets + 147 jitter + 1000 LHS -> 1196 apps, 3570 configs
```

**Step 3 (optional). Quick timing without NCU**, a speedup for every config in a few minutes:
```bash
bash remote_selftest.sh jeevan@10.10.68.102 timing   # -> vapp_samples/timings.csv and speedups.csv
```

**Step 4. NCU sweep with the 100 metrics.** This is the main data collection. For each
configuration, `profile_vapp_sweep.py` does the following:
1. Runs ncu on the server with only the 100 filtered metrics. These are the 78 `--metrics` plus 4 sections, the same as Filtered Test 1.
2. Exports the raw CSV.
3. Copies it to your Mac and checks it with SHA-256.
4. Deletes the job folder on the server, then moves to the next configuration until all of them are done.

On the first run it uploads and compiles `vapp.cu` into `~/cuda/btp_apps/Application Codes/build/vapp/`.
If it is stopped (Ctrl-C, Wi-Fi drop, Mac asleep), run the same command again: finished configs are skipped.
```bash
python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --vapp-limit 1 --no-correlations        # smoke test, 3 configs
caffeinate -i python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --vapp-source preset --no-correlations   # 49 presets
caffeinate -i python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --no-correlations         # all 3570 configs
python3 profile_vapp_sweep.py --remote jeevan@10.10.68.102 --retry-failed --no-correlations        # redo failures at the end
```
Output goes to `NCU_vapp_sweep/` on the Mac:
* `vapp/raw_csv/<tag>_raw.csv`: the 100 metrics of each launch
* `vapp/logs/`
* `run_summary.csv`
* `vapp/metrics_by_launch.csv`
* `vapp_pairs.csv`: one row per (base, DSM) pair, with the knobs, descriptors, speedup, `log2_speedup`, and `base__<metric>` / `dsm__<metric>`

`--no-correlations` skips the correlation step, which you can do later with step 5. Every other option of
`profile_filtered_sweep.py` works (`--dry-run` prints the exact ncu commands, `--timeout`, `--gpu`, ...).

**Step 5. Analysis** (use the venv that has pandas):
```bash
PY="../Application Codes/dsm_speedup_model/.venv/bin/python"
$PY analyze_vapp.py correlate   # vapp_correlations.csv: rho of base, DSM and DSM-vs-base metrics, overall and per pattern
$PY analyze_vapp.py fidelity    # fidelity_report.csv: does each preset look like its real kernel?
$PY analyze_vapp.py transfer    # transfer_report.csv: train on virtual apps, predict your real pairs
```
`transfer` is the honest test of whether the synthetic data helps. A model trained only on
virtual apps predicts the speedups of your real mm/atm/histogram/fft/pathfinder pairs.

---

## 5. What has been tested, and what hasn't

* `vapp.cu` compiles cleanly for sm_90 and sm_120 with CUDA 13.
* There is no GPU here, so every kernel was run on a CPU emulation of CUDA (`vapp_emu.h`).
  Each GPU thread is a real thread, and `__syncthreads` / `cluster.sync` are real barriers.
  * All 64 self-test configs and 48 random samples passed (111 OK, plus 1 DSM_SKIPPED where the DSM histogram needs 200 KB of smem, which the self-test checks on purpose).
  * A mutation test (deliberately broken halo exchange) was caught as `WRONG`.
* **Not yet run on the GPU.** Timings, NCU metrics and the realism of the speedups still need the server (steps 1–4).

Build the emulator yourself with `g++ -std=c++20 -O1 -pthread -x c++ -DVAPP_EMU vapp.cu -o vapp_emu`.

## 6. Known simplifications

* `tile` uses 1-D clusters along x, so only the A panel is shared. Your mm uses 2-D clusters that share A and B.
* `stencil` is 1-D. `depth` stands in for the halo volume of a 2-D or 3-D tile edge.
* `rmw` is lock-free (atomicAdd or a CAS loop), while atm takes locks.
* Needleman-Wunsch is approximated by `scan` (a dependency chain between blocks), not a real 2-D wavefront.
* SHOC fft is modelled as one long butterfly.
* Clusters of 16 can't be scheduled on the RTX PRO 4000, so the sampler uses 2, 4 and 8.
