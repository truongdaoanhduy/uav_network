#!/usr/bin/env bash
# Usage: bash tools/reproduce_cpu.sh PYTHON WORLD_SOURCE RUN_LABEL
# Reproduce the activation study sequentially. Uses one base seed, 44.
set -euo pipefail
BASELINE_PY="${1:?Pass the existing CPU venv Python}"
UAV_WORLD_ROOT="${2:?Pass the V399R1 source root}"
RUN_LABEL="${3:?Pass a new evidence label, e.g. reproduction_01}"
case "$RUN_LABEL" in *[!a-zA-Z0-9_-]*) echo 'Use letters, numbers, underscore or dash in RUN_LABEL'; exit 2;; esac
BASELINE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASELINE_ROOT"
"$BASELINE_PY" tools/record_run.py --root "$BASELINE_ROOT" --name "${RUN_LABEL}_tests" --timeout 120 -- \
  "$BASELINE_PY" -m pytest tests -q
PROFILES=(a0_tanh_raw a1_actor_relu_raw a2_both_relu_raw a3_tanh_obsnorm a4_actor_relu_obsnorm a5_both_relu_obsnorm a6_both_relu_obsnorm_actor_ln a7_relu_obsnorm_reward_scaled a8_relu_obsnorm_soft_logit_l2)
for PROFILE in "${PROFILES[@]}"; do
  "$BASELINE_PY" tools/record_run.py --root "$BASELINE_ROOT" --name "${RUN_LABEL}_${PROFILE}_offline" --timeout 600 -- \
    "$BASELINE_PY" -m uav_baselines.run_replay --config "configs/${PROFILE}.json" \
    --dataset data/REAL_REPLAY_512_V398.npz --out "evidence/${RUN_LABEL}_${PROFILE}_offline" \
    --seed 44 --updates 1000 --batch 64
done
for PROFILE in "${PROFILES[@]}"; do
  "$BASELINE_PY" tools/record_run.py --root "$BASELINE_ROOT" --name "${RUN_LABEL}_${PROFILE}_world" --timeout 900 -- \
    "$BASELINE_PY" -m uav_baselines.run_world --config "configs/${PROFILE}.json" \
    --world-root "$UAV_WORLD_ROOT" --out "evidence/${RUN_LABEL}_${PROFILE}_world" \
    --seed 44 --steps 512 --warmup 64 --num-envs 4 --horizon 200 --eval-horizon 128 --batch 64 --capacity 4096
done
