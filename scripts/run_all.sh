#!/usr/bin/env bash
# Phase 4: all 12 runs = 2 architectures x 2 conditions x 3 seeds.
# On a CPU we run the CNN and GRU queues side by side (2 threads each).
# On a GPU you can simply run:  bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p runs
queue() {
  arch=$1
  for seed in 0 1 2; do
    for cond in complete partial; do
      python -m src.train --arch "$arch" --condition "$cond" --seed "$seed" --threads 2 \
        > "runs/log_${arch}_${cond}_seed${seed}.txt" 2>&1
    done
  done
}
queue cnn &
queue gru &
wait
echo "all 12 runs done"
