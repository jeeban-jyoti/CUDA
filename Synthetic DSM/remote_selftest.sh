#!/usr/bin/env bash
# remote_selftest.sh - check the virtual-app kernels on the GPU server before the sweep.
#
# Run on your Mac from the "Synthetic DSM" folder:
#     bash remote_selftest.sh jeevan@10.10.68.102            # 64 self-test configs (about a minute)
#     bash remote_selftest.sh jeevan@10.10.68.102 timing     # + quick timing of every sampled config (no ncu)
#
# It uploads vapp.cu (and the batch files), compiles it with CUDA 13 on the
# server, runs it on GPU 1, copies the CSV results back here and deletes its
# folder on the server.  Nothing is profiled with ncu; that is profile_vapp_sweep.py.
set -euo pipefail

HOST=${1:?usage: bash remote_selftest.sh USER@HOST [timing]}
MODE=${2:-selftest}
GPU=${GPU:-1}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
RDIR='~/cuda/btp_apps/vapp_selftest'          # temporary folder on the server
cd "$(dirname "$0")"

# one ssh connection for every step (you type the password at most once)
CTL="$HOME/.ssh/vapp-selftest-%r@%h:%p"
SSH=(ssh -o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=600)
trap '"${SSH[@]}" -O exit "$HOST" 2>/dev/null || true' EXIT

files=(vapp.cu selftest.txt)
[ "$MODE" = timing ] && files+=(vapp_samples/batch.txt)

echo "== uploading ${files[*]} to $HOST:$RDIR"
"${SSH[@]}" "$HOST" "rm -rf $RDIR && mkdir -p $RDIR"
tar -cf - "${files[@]}" | "${SSH[@]}" "$HOST" "tar -xf - -C $RDIR"

echo "== compiling on the server (sm_120)"
"${SSH[@]}" "$HOST" "cd $RDIR && $NVCC -O3 -std=c++17 -arch=sm_120 -o vapp.bin vapp.cu"

echo "== self-test on GPU $GPU"
"${SSH[@]}" "$HOST" "cd $RDIR && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ./vapp.bin batch=selftest.txt > selftest_gpu.csv" \
    || echo "!! vapp.bin stopped early (CUDA error?); the rows so far are still copied back"
"${SSH[@]}" "$HOST" "cat $RDIR/selftest_gpu.csv" > selftest_gpu.csv

if [ "$MODE" = timing ]; then
    echo "== timing every config of vapp_samples/batch.txt (reps=5, no ncu; a few minutes)"
    "${SSH[@]}" "$HOST" "cd $RDIR && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU ./vapp.bin batch=vapp_samples/batch.txt > timings.csv" \
        || echo "!! vapp.bin stopped early; the rows so far are still copied back"
    "${SSH[@]}" "$HOST" "cat $RDIR/timings.csv" > vapp_samples/timings.csv
    python3 vapp_gen.py collect vapp_samples/timings.csv
fi

echo "== removing $RDIR from the server"
"${SSH[@]}" "$HOST" "rm -rf $RDIR"

# status is the 3rd CSV column
bad=$(awk -F, 'NR>1 && $3!="OK" && !($1=="hist_glob_c1" && $3=="DSM_SKIPPED")' selftest_gpu.csv)
total=$(($(wc -l < selftest_gpu.csv) - 1))
if [ -z "$bad" ]; then
    echo "SELF-TEST PASSED: all $total configs OK (hist_glob_c1 is skipped on purpose). Results in selftest_gpu.csv"
else
    echo "SELF-TEST PROBLEMS (send these rows to Claude):"
    echo "$bad"
    exit 3
fi
