#!/bin/bash
# Full GPU pipeline for one model, then the analysis that needs no GPU.
# Usage: src/run_model.sh <tag> <hf_model_id> <revision>     e.g. src/run_model.sh qwen38_27b Qwen/Qwen3.8-27B 3756...
#   forward.py        sequences + forward pass; caches fp16 activations under $FZ_CACHE (default /dev/shm/fz27b)
#   convergence.py    behavioural convergence gate (restricted KL vs k-symbol-memory baselines; k_eff >= 2)
#   probes.py         nested leave-one-sequence-out ridge belief probes at t in [15000, 20000); selects the layer
#   kl_per_token.py   per-token KL to the ideal predictor at every position (learning curves)
#   map_trajectory.py belief probes and NTP baseline in log-spaced context windows (map formation over context)
set -euo pipefail
cd "$(dirname "$0")" && . ./env.sh
TAG=$1; MID=$2; REV=$3
mkdir -p ../results/$TAG
python forward.py "$TAG" "$MID" "$REV"
python convergence.py "$TAG"
python probes.py "$TAG"
python kl_per_token.py "$TAG" "$MID" "$REV"
python map_trajectory.py "$TAG" "$MID" "$REV"
