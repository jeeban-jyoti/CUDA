#!/usr/bin/env bash
# remote_selftest.sh - build the 32 real apps on the GPU server and check them before the sweep.
#
# Run on your Mac from the real_apps folder:
#     bash remote_selftest.sh jeevan@10.10.68.102             # build + 144 small check=2 runs (a few minutes)
#     bash remote_selftest.sh jeevan@10.10.68.102 defaults    # + every app once at its default size
#                                                              #   (check=1 reps=3 warmup=1, prints the speedups)
#     APPS="mm fft" bash remote_selftest.sh jeevan@10.10.68.102   # only some apps
#
# It uploads the .cu files (+ emu/, tools/), compiles them with CUDA 13 on the
# server (tools/build_all.sh, sm_120), runs the small test configurations of
# tools/emu_tests.txt with check=2 (full CPU reference) on GPU 1, copies the
# results back here (selftest_gpu.csv, selftest_logs/) and deletes its folder
# on the server.  The compiled binaries are also installed where
# profile_real_sweep.py looks for them (build/real_apps/ next to the other
# sweeps' binaries), so the sweep does not compile them again.
# Nothing is profiled with ncu; that is profile_real_sweep.py.
#
# Environment: GPU (default 1), NVCC (default /usr/local/cuda/bin/nvcc),
# ARCH (default sm_120), JOBS (parallel compiles, default 8), APPS (default all),
# INSTALL=0 (do not install the binaries), RUN_TIMEOUT (seconds per run, default 120).
set -euo pipefail

HOST=${1:?usage: bash remote_selftest.sh USER@HOST [defaults]}
MODE=${2:-selftest}
GPU=${GPU:-1}
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
ARCH=${ARCH:-sm_120}
JOBS=${JOBS:-8}
APPS=${APPS:-}
INSTALL=${INSTALL:-1}
RUN_TIMEOUT=${RUN_TIMEOUT:-120}
RDIR='"$HOME"/cuda/btp_apps/real_selftest'                          # temporary folder on the server
BDIR='"$HOME"/"cuda/btp_apps/Application Codes/build/real_apps"'    # profile_real_sweep.py's binaries
cd "$(dirname "$0")"
case "$MODE" in selftest|defaults) ;; *) echo "unknown mode '$MODE' (selftest or defaults)"; exit 2;; esac

# one ssh connection for every step (you type the password at most once)
CTL="$HOME/.ssh/real-selftest-%r@%h:%p"
SSH=(ssh -o ControlMaster=auto -o ControlPath="$CTL" -o ControlPersist=600)
trap '"${SSH[@]}" -O exit "$HOST" 2>/dev/null || true' EXIT

# the test list: <app> [!expected-exit-code] key=value ...
if [ -n "$APPS" ]; then
    : > .selftest_list.txt
    for a in $APPS; do
        [ -f "$a.cu" ] || { echo "no $a.cu here"; exit 2; }
        grep -E "^$a( |$)" tools/emu_tests.txt >> .selftest_list.txt || true
    done
else
    grep -vE '^\s*(#|$)' tools/emu_tests.txt > .selftest_list.txt
fi
apps_built=${APPS:-$(ls *.cu | sed 's/\.cu$//' | tr '\n' ' ')}
if [ "$MODE" = defaults ]; then
    : > .defaults_list.txt
    for a in $apps_built; do echo "$a" >> .defaults_list.txt; done
fi

# runs one list on the server: writes <out>.csv and logs/<out>/<n>_<app>.log
cat > .run_list.sh <<'EOS'
#!/usr/bin/env bash
list=$1; extra=$2; out=$3; tmo=$4
mkdir -p "logs/$out"
echo "n,app,expect,rc,status,speedup,seconds,args" > "$out.csv"
n=0
while IFS= read -r line || [ -n "$line" ]; do
    line=${line%%#*}
    set -- $line
    [ $# -eq 0 ] && continue
    app=$1; shift
    expect=0
    case "${1:-}" in !*) expect=${1#!}; shift;; esac
    args="$*"
    n=$((n + 1))
    log="logs/$out/$(printf %03d $n)_$app.log"
    if [ ! -x "bin/$app.bin" ]; then
        echo "$n,$app,$expect,NOBIN,,,0,$args" >> "$out.csv"
        continue
    fi
    t0=$(date +%s.%N)
    timeout -k 10 "$tmo" "./bin/$app.bin" $args $extra > "$log" 2>&1
    rc=$?
    t1=$(date +%s.%N)
    res=$(grep '^RESULT ' "$log" | tail -1)
    st=$(printf '%s\n' "$res" | sed -n 's/.* status=\([A-Z_]*\).*/\1/p')
    sp=$(printf '%s\n' "$res" | sed -n 's/.* speedup=\([-0-9.]*\).*/\1/p')
    [ "$rc" = 124 ] && st=TIMEOUT
    echo "$n,$app,$expect,$rc,$st,$sp,$(awk "BEGIN{printf \"%.2f\", $t1-$t0}"),$args" >> "$out.csv"
    printf '.'
done < "$list"
echo
EOS

files=(*.cu emu tools .selftest_list.txt .run_list.sh)
[ "$MODE" = defaults ] && files+=(.defaults_list.txt)
echo "== uploading the apps to $HOST:~/cuda/btp_apps/real_selftest"
"${SSH[@]}" "$HOST" "rm -rf $RDIR && mkdir -p $RDIR"
COPYFILE_DISABLE=1 tar -cf - "${files[@]}" | "${SSH[@]}" "$HOST" "tar -xf - -C $RDIR"

echo "== compiling on the server ($ARCH, $JOBS at a time; a few minutes)"
"${SSH[@]}" "$HOST" "cd $RDIR && NVCC=$NVCC ARCH=$ARCH JOBS=$JOBS bash tools/build_all.sh $APPS" \
    || echo "!! some apps did not compile (their tests show NOBIN; the compiler output is in selftest_logs/build/)"

if [ "$INSTALL" = 1 ]; then
    echo "== installing the binaries for profile_real_sweep.py (~/cuda/btp_apps/Application Codes/build/real_apps)"
    "${SSH[@]}" "$HOST" "cd $RDIR && mkdir -p $BDIR && for a in $apps_built; do
        [ -x bin/\$a.bin ] || continue
        cp -f \$a.cu $BDIR/\$a.cu && cp -f bin/\$a.bin $BDIR/\$a.bin.tmp && mv -f $BDIR/\$a.bin.tmp $BDIR/\$a.bin &&
        sha256sum \$a.cu | cut -d' ' -f1 > $BDIR/\$a.bin.src.sha256
    done"
fi

echo "== self-test on GPU $GPU ($(wc -l < .selftest_list.txt | tr -d ' ') small runs, check=2)"
"${SSH[@]}" "$HOST" "cd $RDIR && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU bash .run_list.sh .selftest_list.txt check=2 selftest $RUN_TIMEOUT" \
    || echo "!! the test runner stopped early; the rows so far are still copied back"
if [ "$MODE" = defaults ]; then
    echo "== every app at its default size on GPU $GPU (check=1 reps=3 warmup=1; can take ~10 min)"
    "${SSH[@]}" "$HOST" "cd $RDIR && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU bash .run_list.sh .defaults_list.txt 'check=1 reps=3 warmup=1' defaults 600" \
        || echo "!! the defaults runner stopped early; the rows so far are still copied back"
fi

echo "== copying the results back"
rm -rf selftest_logs
mkdir -p selftest_logs
"${SSH[@]}" "$HOST" "cd $RDIR && mkdir -p logs/build && cp bin/*.log logs/build/ 2>/dev/null; cat selftest.csv" > selftest_gpu.csv
[ "$MODE" = defaults ] && "${SSH[@]}" "$HOST" "cat $RDIR/defaults.csv" > defaults_gpu.csv
"${SSH[@]}" "$HOST" "cd $RDIR/logs && tar -cf - ." | tar -xf - -C selftest_logs

echo "== removing ~/cuda/btp_apps/real_selftest from the server"
"${SSH[@]}" "$HOST" "rm -rf $RDIR"
rm -f .selftest_list.txt .defaults_list.txt .run_list.sh

# pass: exit code 0 and status OK, or the expected exit code of a "!N" line.
# Cluster size 16 is non-portable: DSM_SKIPPED there means this GPU does not allow it (fine).
check() {
    awk -F, 'NR > 1 {
        ok = ($3 == 0 && $4 == "0" && $5 == "OK") || ($3 != 0 && $4 == $3)
        c16 = ($5 == "DSM_SKIPPED" && $8 ~ /(^| )cluster=16( |$)/)
        if (c16) skipped16++
        else if (!ok) { print "  " $0; bad++ }
        total++
    } END { printf "TOTAL %d %d %d\n", total, bad + 0, skipped16 + 0 }' "$1"
}
out=$(check selftest_gpu.csv)
total=$(echo "$out" | awk '/^TOTAL/ {print $2}'); bad=$(echo "$out" | awk '/^TOTAL/ {print $3}')
s16=$(echo "$out" | awk '/^TOTAL/ {print $4}')
if [ "$MODE" = defaults ]; then
    echo
    echo "default sizes (speedup = baseline time / DSM time):"
    awk -F, 'NR > 1 {printf "  %-18s %-12s speedup %-9s %6s s\n", $2, $5, $6, $7}' defaults_gpu.csv
    dbad=$(awk -F, 'NR > 1 && !($4 == "0" && $5 == "OK")' defaults_gpu.csv)
    [ -n "$dbad" ] && { echo "default-size runs that did not end OK:"; echo "$dbad" | sed 's/^/  /'; }
fi
echo
if [ "$bad" = 0 ] && [ "$total" -gt 0 ]; then
    echo "SELF-TEST PASSED: all $total runs OK ($s16 cluster=16 runs DSM_SKIPPED: non-portable size not allowed on this GPU)."
    echo "Results in selftest_gpu.csv, program output in selftest_logs/"
else
    echo "SELF-TEST PROBLEMS: $bad of $total runs (send these rows and their selftest_logs/selftest/<n>_<app>.log to Claude):"
    echo "$out" | grep -v '^TOTAL'
    exit 3
fi
