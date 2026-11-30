#!/bin/bash
# Builds every real_apps/*.cu into real_apps/bin/<app>.bin
#   bash tools/build_all.sh            # all apps, sm_120
#   ARCH=sm_90 bash tools/build_all.sh # Hopper
#   bash tools/build_all.sh mm fft bfs # only these
# Environment: NVCC (default nvcc), ARCH (default sm_120), JOBS (default 4),
# EXTRA (extra nvcc flags, e.g. EXTRA='-DAPP_DEFAULT_ARGS="\"n=8192\""').
set -u
cd "$(dirname "$0")/.."
NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-sm_120}
JOBS=${JOBS:-4}
EXTRA=${EXTRA:-}
mkdir -p bin
if [ $# -gt 0 ]; then apps="$*"; else apps=$(ls *.cu | sed 's/\.cu$//'); fi
fail=0
build() {
    if $NVCC -O3 -std=c++17 -arch="$ARCH" $EXTRA -o "bin/$1.bin" "$1.cu" > "bin/$1.log" 2>&1; then
        echo "ok    $1"
    else
        echo "ERROR $1 (see bin/$1.log)"
        return 1
    fi
}
export -f build
export NVCC ARCH EXTRA
printf '%s\n' $apps | xargs -P "$JOBS" -I{} bash -c 'build {}' || fail=1
exit $fail
