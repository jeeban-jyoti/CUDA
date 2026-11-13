# Filtered Test 1

Re-profiles all 5 applications, but ncu collects only the 100 shortlisted
baseline metrics, mm also sweeps the cluster size, the problem sizes are larger
than in `../Application Codes/profile_all_sweep.py`, and the only analysis is the
correlation of those 100 metrics with the DSM/TBC speedup.

| file | what it is |
|---|---|
| `profile_filtered_sweep.py` | the sweep + correlation script (run on your Mac, like the old one) |
| `mm_cluster.cu` | mm with the cluster size as a 4th argument and any N that is a multiple of 512 (1024 to 16384); the script uploads and compiles it on the server |
| `metrics_100.csv` | the 100 metrics, their group (A-K), the direction research predicts, and how ncu collects each |
| `preview_old_data/correlations_100_metrics.csv` | preview only: the same 100-metric correlation computed from the OLD sweep (85 pairs, mm at cluster 4 only) |

## Configuration levels

`--level` picks how big the grid is. Because ncu now collects ~100 metrics
instead of the full set, the default is the larger grid.

| app | `--level original` (old grid) | `--level default` | `--level extended` |
|---|---|---|---|
| mm | 96: N 1024/2048/4096/8192 x tile 32/64/128 x block 16/32 x cluster 1/2/4/8 | **168**: adds N 1536, 3072, 6144 | 216: adds N 12288, 16384 |
| atm | 28 | **100**: accounts 256/1024/4096/8192 crossed with mode x tb x backoff | 348: also tb 32/64, tpb 256/512 |
| histogram (3 variants) | 18: n 1e5, 1e7 | **108**: n 1e5/1e6/1e7/1e8 x bins 1024/6400/12000 | 444 |
| pathfinder (5 variants) | 15 | **64**: rows 8/32/128 for the batch variants, rows 256/1024/2048 for grid and cluster | 72 |
| fft (3 variants) | 36: sizes 16, 256, 1K, 4K, 16K, 64K | **78**: every power of two 16 ... 65536 | 102: up to 2^20 |
| **total** | **193** | **518** | **1182** |

Notes on the sizes:

* Everything fits easily in the GPU's memory: the largest inputs are mm N=16384
  (3 matrices, 3.2 GB), histogram n=1e8 (400 MB) and fft 2^20.
* mm N is a multiple of 512 so that the N/128 tile grid always splits into 4x2
  clusters. N 12288/16384 are only in `extended` because one N=12288 set costs
  about 3.4x an N=8192 set, which was already the slowest part of the old sweep.
* In the old sweep, `pathfinder-cluster` was WRONG for every cluster size,
  `pathfinder-batch-cluster` FAILed at cluster 4/8, `fft-cluster` was WRONG at
  65536 and `fft-generic-cluster` FAILed at 16384/65536. Those runs are cheap
  (seconds each) and are kept, but runs that are not OK give no pairs, so most of
  the extra data comes from mm, atm, histogram and fft.
* atm runs that livelock stop at the 5-minute atm cap (marked TIMEOUT), as before.

## Run

```bash
cd ~/"Desktop/Study/BTP Cuda/Filtered Test 1"
python3 profile_filtered_sweep.py --list                                   # 518 configurations
# 1-minute smoke test: builds mm_cluster.bin on the server, profiles one config,
# and warns if any of the 100 metrics is missing from the filtered collection
python3 profile_filtered_sweep.py --remote jeevan@10.10.68.102 --apps mm --match 'N1024_tile32_block16_cluster1$'
# full sweep (resumable: run the same command again after any stop)
caffeinate -i python3 profile_filtered_sweep.py --remote jeevan@10.10.68.102
# or split it, e.g. the quick apps first and mm last
caffeinate -i python3 profile_filtered_sweep.py --remote jeevan@10.10.68.102 --apps fft histogram pathfinder atm
caffeinate -i python3 profile_filtered_sweep.py --remote jeevan@10.10.68.102 --apps mm
```

Rough time for `default`, scaled from the old sweep log: mm 2-4 h (N 6144 and
8192 are most of it), atm 1-3 h (mostly 5-minute livelock timeouts), the rest
under 1 h. Every finished configuration is saved, so a stopped run continues
where it left off when you run the same command again.

Result: `NCU_filtered_sweep/correlations_100_metrics.csv` (one row per metric:
rank, Spearman rho pooled / per baseline / design-adjusted, p and FDR q values,
Pearson on log values, per-family rho, and whether the sign matches the research
prediction). `pairs_dataset.csv` next to it holds every baseline/DSM pair with the
100 baseline metrics, if you want to redo the statistics yourself.

## Why mm had only 24 points before

The old `mm.bin` takes only `<N> <TILE> <BLOCK>`. Its DSM kernels are compiled
with `__cluster_dims__(2, 2, 1)` and launched with a fixed 2x2 cluster, so the
cluster size could not be passed at all and the old sweep had no cluster axis
for mm: 4 N x 3 tile x 2 block = 24 runs (each with 5 kernels).
`mm_cluster.cu` takes the cluster size at run time (1 -> 1x1, 2 -> 2x1,
4 -> 2x2, 8 -> 4x2, 16 -> 4x4), so the old grid gives 24 x 4 = 96 mm
configurations, and the new default grid 42 x 4 = 168.
Cluster size 16 is allowed with `--allow-nonportable`, but on the server's
RTX PRO 4000 Blackwell a 16-block cluster cannot be scheduled
(`cudaOccupancyMaxActiveClusters` returns 0), so those runs would produce no
DSM data.
