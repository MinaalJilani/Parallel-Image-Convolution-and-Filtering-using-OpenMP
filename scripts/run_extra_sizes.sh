#!/usr/bin/env bash
# Benchmarks a smaller and a larger image with identical settings, so image sizes
# can be compared fairly. 4000x3000 (results/full.csv) sits in the middle:
# each size has 4 times the pixels of the one before it.
#
# Usage:  bash scripts/run_extra_sizes.sh
# Keep the laptop plugged in and idle while it runs.

set -eo pipefail            # stop at the first error
cd "$(dirname "$0")/.."     # go to the project folder

export OMP_PROC_BIND=close OMP_PLACES=cores   # same thread pinning as the full run

for size in 2000x1500 8000x6000; do
    echo "===== $size ====="
    ./build/benchmark --size "$size" --threads 1,2,4,8,16 --reps 5 \
        --experiments threads,schedule,separable --chunks 0 --blur-sizes 15 \
        --out "results/size_$size.csv" | tee "results/size_${size}_log.txt"
done

echo "All sizes finished."
