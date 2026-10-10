#!/usr/bin/env bash
# run_all.sh - run every BTP application and save one log per run in
#              <app>/logs/<run-name>.log, plus logs/run_summary.txt
#
#   ./run_all.sh                 # all apps on GPU 1
#   GPU=0 ./run_all.sh mm fft    # selected apps on GPU 0
#   TIMEOUT=600 ./run_all.sh     # per-run timeout in seconds (default 300)
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
B="$ROOT/build"
GPU="${GPU:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # make GPU indices match nvidia-smi
export CUDA_VISIBLE_DEVICES="$GPU"
GPU_NAME="$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader -i "$GPU")"
SUMMARY="$ROOT/logs/run_summary.txt"
mkdir -p "$ROOT/logs"

run() {  # run <app> <log-name> <command...>
  local app="$1" name="$2"; shift 2
  local dir="$ROOT/$app/logs"; mkdir -p "$dir"
  local f="$dir/$name.log"
  {
    echo "# command : ${*#$B/}"
    echo "# date    : $(date "+%Y-%m-%d %H:%M:%S")"
    echo "# gpu     : [$GPU] $GPU_NAME"
    echo "# host    : $(hostname)"
    echo
  } > "$f"
  local s e rc
  s=$(date +%s.%N)
  timeout "${TIMEOUT:-300}" "$@" >> "$f" 2>&1; rc=$?
  e=$(date +%s.%N)
  local wall; wall=$(awk "BEGIN{printf \"%.3f\", $e-$s}")
  local status="OK"
  [ "$rc" -eq 124 ] && status="TIMEOUT"
  [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] && status="FAIL"
  # Programs that print a correctness verdict
  grep -qiE "wrong|not the same|FAILED|ERROR|mismatch|incorrect" "$f" && [ "$status" = "OK" ] && status="WRONG"
  printf "\n# exit code: %d   wall time: %s s   status: %s\n" "$rc" "$wall" "$status" >> "$f"
  printf "%-11s %-48s %-8s exit=%-4d %8ss\n" "$app" "$name" "$status" "$rc" "$wall" | tee -a "$SUMMARY"
}

APPS=("$@")
selected() { [ "${#APPS[@]}" -eq 0 ] && return 0; for a in "${APPS[@]}"; do [ "$a" = "$1" ] && return 0; done; return 1; }

echo "=== run_all.sh  $(date "+%Y-%m-%d %H:%M:%S")  GPU [$GPU] $GPU_NAME ===" | tee -a "$SUMMARY"

# ---------------- mm ----------------
if selected mm; then
  for N in 1024 2048 4096 8192; do
    for cfg in "32 16" "32 32" "64 16" "64 32" "128 16" "128 32"; do
      set -- $cfg
      run mm "mm_N${N}_T$1_B$2" "$B/mm/mm.bin" "$N" "$1" "$2"
    done
  done
fi

# ---------------- atm ----------------
if selected atm; then
  A="$B/atm/atm-90.bin"
  run atm "atm_global_tb16"          "$A" --mode global --total-thread-blocks 16
  run atm "atm_global_tb16_backoff"  "$A" --mode global --total-thread-blocks 16 --use-random-backoff
  run atm "atm_shared_tb1"           "$A" --mode shared --total-thread-blocks 1
  for tb in 1 2 4 8 16; do
    run atm "atm_cluster-centralized_tb${tb}" "$A" --mode cluster-centralized --total-thread-blocks $tb --cluster-dim-x $tb
    run atm "atm_cluster-distributed_tb${tb}" "$A" --mode cluster-distributed --total-thread-blocks $tb --cluster-dim-x $tb
  done
fi

# ---------------- histogram ----------------
if selected histogram; then
  H="$B/histogram"
  for n in 100000 10000000; do
    run histogram "histogram_baseline_n${n}" "$H/histogram.bin" --Array_Size=$n
    for c in 1 2 4 8; do
      run histogram "histogram-cluster_c${c}_n${n}" "$H/histogram-cluster.bin" --Array_Size=$n --Blocks_per_Cluster=$c
    done
    for t in 1024 2048 4096 8192; do
      run histogram "histogram-generic-cluster_t${t}_n${n}" "$H/histogram-generic-cluster.bin" --Array_Size=$n --Threads_per_Block=$t
    done
  done
fi

# ---------------- pathfinder ----------------
if selected pathfinder; then
  P="$B/pathfinder"
  run pathfinder "pathfinder_default"        "$P/pathfinder.bin"
  run pathfinder "pathfinder-batch_default"  "$P/pathfinder-batch.bin"
  run pathfinder "pathfinder-grid_default"   "$P/pathfinder-grid.bin"
  for c in 2 4 8; do
    run pathfinder "pathfinder-cluster_c${c}" "$P/pathfinder-cluster.bin" --ClusterSize=$c
  done
  run pathfinder "pathfinder-batch-cluster_default" "$P/pathfinder-batch-cluster.bin"
  run pathfinder "pathfinder-batch-cluster_c8"      "$P/pathfinder-batch-cluster.bin" --ClusterSize=8
fi

# ---------------- fft ----------------
if selected fft; then
  F="$B/fft"
  for s in 16 256 1024 4096 16384 65536; do
    run fft "fft_n${s}"                 "$F/fft.bin"                 --FFT_size=$s
    run fft "fft-generic-cluster_n${s}" "$F/fft-generic-cluster.bin" --FFT_size=$s
    for c in 1 2 4 8; do
      run fft "fft-cluster_c${c}_n${s}" "$F/fft-cluster.bin" --FFT_size=$s --ClusterSize=$c
    done
  done
fi

echo "=== done $(date "+%Y-%m-%d %H:%M:%S") ===" | tee -a "$SUMMARY"
