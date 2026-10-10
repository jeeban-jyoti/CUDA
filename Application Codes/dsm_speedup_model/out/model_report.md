```

==============================================================================
1. MODEL CARD
==============================================================================
model            : svr C=30 | top10 rates
selected by      : guarded
trained on       : 85 pairs, 36 baseline runs, apps = atm, fft, histogram, mm, pathfinder
DSM families     : 9
                   - atm:global->cluster_centralized
                   - atm:global->cluster_distributed
                   - fft:relaunch->KERNAL_CLUSTER
                   - fft:relaunch->generic_cluster
                   - histogram:Hist_kernel->clusterHistkernel
                   - histogram:Hist_kernel->generic_cluster
                   - mm:baseline->dsm_pull
                   - mm:baseline->dsm_push
                   - pathfinder:batch->batch_cluster
inputs           : 7 design + 10 baseline metrics
speedup range    : 0.022x .. 1.441x seen in training (predictions are clipped to it)

==============================================================================
2. ACCURACY (out-of-fold)
==============================================================================
error factor x1.50 = prediction is 1.5x too high or too low
CV scheme               new config (leave-one-baseline-out)  new kernel (leave-one-app-out)
MAE (log2)                                            0.507                           1.440
mean error factor                                     1.421                           2.713
median error factor                                   1.084                           2.476
R2 (log2)                                             0.584                          -0.367
Spearman rank                                         0.755                          -0.294
direction acc                                         0.953                           0.871
balanced direction acc                                0.887                           0.493
within 25%                                            0.682                           0.035
within 2x                                             0.824                           0.388
MAE of guessing avg                                   1.311                           1.347
skill vs guessing                                     0.613                          -0.069

==============================================================================
3. ERROR BY APPLICATION AND BY DSM FAMILY
==============================================================================
bias > 0 = model too optimistic about DSM, < 0 = too pessimistic
       app  pairs  actual median speedup  baseline: MAE  baseline: bias  baseline: dir acc  app: MAE  app: bias  app: dir acc
        mm     48                  0.345          0.076          -0.017              1.000     1.261     -0.022         0.875
       fft     16                  0.698          1.122           0.172              0.812     1.467     -0.334         0.750
 histogram     12                  0.100          1.222           1.032              1.000     1.533      1.503         1.000
       atm      8                  0.113          0.403           0.200              1.000     2.050      2.050         1.000
pathfinder      1                  1.441          3.607          -3.607              0.000     3.607     -3.607         0.000

                                  family  pairs  actual median speedup  baseline: MAE  baseline: bias  baseline: dir acc  app: MAE  app: bias  app: dir acc
                   mm:baseline->dsm_pull     24                  0.119          0.083          -0.002                1.0     1.646      0.833         0.875
                   mm:baseline->dsm_push     24                  0.411          0.069          -0.032                1.0     0.876     -0.876         0.875
            fft:relaunch->KERNAL_CLUSTER     15                  0.704          1.158           0.223                0.8     1.540     -0.331         0.733
histogram:Hist_kernel->clusterHistkernel      6                  0.154          1.193           0.869                1.0     1.236      1.175         1.000
  histogram:Hist_kernel->generic_cluster      6                  0.099          1.252           1.194                1.0     1.831      1.831         1.000
         atm:global->cluster_centralized      4                  0.050          0.404           0.404                1.0     3.088      3.088         1.000
         atm:global->cluster_distributed      4                  0.198          0.402          -0.005                1.0     1.011      1.011         1.000
           fft:relaunch->generic_cluster      1                  0.464          0.583          -0.583                1.0     0.380     -0.380         1.000
         pathfinder:batch->batch_cluster      1                  1.441          3.607          -3.607                0.0     3.607     -3.607         0.000

==============================================================================
4. ERROR BANDS (use these as prediction intervals)
==============================================================================
CV scheme                 new config (leave-one-baseline-out) new kernel (leave-one-app-out)
50% of predictions within                               x1.08                          x2.48
80% of predictions within                               x1.77                          x4.55
90% of predictions within                               x3.26                          x6.27
95% of predictions within                               x4.85                          x8.78

==============================================================================
5. PAIRS WHERE DSM WAS ACTUALLY FASTER
==============================================================================
                         family                         config  cluster_size  speedup  pred (baseline cv)  pred (app cv)
          mm:baseline->dsm_pull N=2048.0 tile=128.0 block=16.0             4    1.193               1.046          0.262
          mm:baseline->dsm_pull N=4096.0 tile=128.0 block=16.0             4    1.021               1.101          0.253
          mm:baseline->dsm_pull N=8192.0 tile=128.0 block=16.0             4    1.044               1.037          0.250
          mm:baseline->dsm_push N=2048.0 tile=128.0 block=16.0             4    1.107               1.110          0.242
          mm:baseline->dsm_push N=4096.0 tile=128.0 block=16.0             4    1.082               1.107          0.237
          mm:baseline->dsm_push N=8192.0 tile=128.0 block=16.0             4    1.136               1.036          0.235
   fft:relaunch->KERNAL_CLUSTER                    size=1024.0             4    1.231               1.441          0.320
   fft:relaunch->KERNAL_CLUSTER                    size=1024.0             8    1.369               1.441          0.226
   fft:relaunch->KERNAL_CLUSTER                    size=4096.0             8    1.134               0.606          0.208
pathfinder:batch->batch_cluster         num_grids=4.0 rows=8.0             2    1.441               0.118          0.118

new-config CV flags 80% of the real DSM wins as wins

==============================================================================
6. WORST 10 PREDICTIONS (new-config CV)
==============================================================================
pair_id                                   family                                          config  cluster_size  speedup  pred_speedup_baseline_cv off by
   P109          pathfinder:batch->batch_cluster                          num_grids=4.0 rows=8.0             2    1.441                     0.118 x12.18
   P074             fft:relaunch->KERNAL_CLUSTER                                     size=1024.0             2    0.995                     0.117  x8.47
   P056 histogram:Hist_kernel->clusterHistkernel n=10000000.0 bins=6400.0 blocks=64.0 tpb=1024.0             8    0.030                     0.207  x6.88
   P084             fft:relaunch->KERNAL_CLUSTER                                    size=16384.0             8    0.096                     0.650  x6.75
   P078             fft:relaunch->KERNAL_CLUSTER                                     size=4096.0             2    0.090                     0.445  x4.97
   P083             fft:relaunch->KERNAL_CLUSTER                                    size=16384.0             4    0.086                     0.381  x4.42
   P064   histogram:Hist_kernel->generic_cluster            n=10000000.0 bins=6400.0 blocks=64.0             8    0.043                     0.188  x4.39
   P063   histogram:Hist_kernel->generic_cluster            n=10000000.0 bins=6400.0 blocks=64.0             4    0.060                     0.226  x3.76
   P055 histogram:Hist_kernel->clusterHistkernel n=10000000.0 bins=6400.0 blocks=64.0 tpb=1024.0             4    0.061                     0.224  x3.70
   P062   histogram:Hist_kernel->generic_cluster            n=10000000.0 bins=6400.0 blocks=64.0             2    0.098                     0.266  x2.71

==============================================================================
7. WHAT THE MODEL RELIES ON (permutation importance, in-sample)
==============================================================================
                                                                                 input             kind  MAE increase    std  spearman with target
                          sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed               SM        0.4545 0.0501               -0.4908
     sm__pipe_fmaheavy_subpipe_alulite_cycles_active.sum.pct_of_peak_sustained_elapsed               SM        0.4398 0.0684               -0.5019
                                                                      dsm_remote_write           design        0.2887 0.0317                0.2421
l1tex__t_output_wavefronts_pipe_lsu_mem_global_op_ld.sum.pct_of_peak_sustained_elapsed        L1/shared        0.2747 0.0311               -0.4853
                                                                       dsm_remote_read           design        0.2053 0.0286               -0.1013
                                                                     dsm_remote_atomic           design        0.2039 0.0181               -0.4476
             sm__memory_throughput_internal_activity.sum.pct_of_peak_sustained_elapsed               SM        0.1718 0.0263               -0.4878
                                               gcc__average_cache_request_hit_rate.pct            other        0.1512 0.0203                0.4865
                                                                          cluster_size           design        0.1343 0.0210               -0.1182
                                                                       dsm_centralized           design        0.1279 0.0286               -0.3328
                                                                     log2_cluster_size           design        0.1268 0.0264               -0.1182
                                            derived__smsp__inst_executed_op_branch_pct          derived        0.1206 0.0120               -0.3852
                   lts__d_atomic_input_cycles_active.max.pct_of_peak_sustained_elapsed               L2        0.1148 0.0209               -0.4097
                                                               dsm_generic_large_block           design        0.0865 0.0071               -0.2111
                                               smsp__warps_active.avg.per_cycle_active SM sub-partition        0.0857 0.0113               -0.4463
                                                 sm__warps_active.avg.per_cycle_active               SM        0.0595 0.0137               -0.4157
                                                                    launch__stack_size    launch config        0.0594 0.0086                0.4516

==============================================================================
8. MODEL COMPARISON (from step 3, sorted by the selection score)
==============================================================================
 rank                             model  baseline:MAE_log2  baseline:R2_log2  app:MAE_log2  app:R2_log2  passes_guard  combined
    1            svr C=30 | top10 rates              0.507             0.584         1.440       -0.367          True     0.728
    2            svr C=10 | top10 rates              0.508             0.586         1.412       -0.306          True     0.718
    3            svr C=10 | top20 rates              0.518             0.544         1.447       -0.336          True     0.735
    4 ensemble | svr + gaussian + ridge              0.524             0.615         1.391       -0.290          True     0.717
    5             svr C=3 | top10 rates              0.529             0.564         1.391       -0.245          True     0.718
    6            svr C=30 | top20 rates              0.544             0.500         1.452       -0.342          True     0.747
    7    gaussian process | top20 rates              0.544             0.476         1.380       -0.357          True     0.720
    8                  svr C=10 | top20              0.557             0.525         1.447       -0.426          True     0.750
    9             svr C=3 | top20 rates              0.560             0.497         1.455       -0.347          True     0.754
   10                  svr C=30 | top20              0.575             0.487         1.447       -0.421          True     0.757
   11    gaussian process | top40 rates              0.586             0.480         1.374       -0.239          True     0.734
   12                   svr C=3 | top20              0.610             0.471         1.438       -0.367          True     0.767

==============================================================================
HOW TO READ THIS
==============================================================================
- 'new config' = the model has seen this kernel at other sizes/configs; that is the
  regime the numbers above say it is useful for.
- 'new kernel' = the kernel's application was never in training. With only 5 apps
  this score is noisy; skill <= 0 means it is no better than guessing the average.
  Adding more applications with DSM twins is what improves this number.

```
