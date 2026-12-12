#!/usr/bin/env bash
# Actual recorded nine-case CPU World comparison; one command at a time.
set -euo pipefail
STUDY_ROOT="${1:?Pass study root}"
STUDY_PY="${2:?Pass CPU Python}"
UAV_WORLD_ROOT="${3:?Pass unchanged V399R1 source root}"
cd "$STUDY_ROOT"
CASES=(a0_tanh_raw a1_actor_relu_raw a2_both_relu_raw a3_tanh_obsnorm a4_actor_relu_obsnorm a5_both_relu_obsnorm a6_both_relu_obsnorm_actor_ln a7_relu_obsnorm_reward_scaled a8_relu_obsnorm_soft_logit_l2)
for INDEX in "${!CASES[@]}"; do
  PROFILE="${CASES[$INDEX]}"
  RUN_NAME="$((14+INDEX))_WORLD_A${INDEX}"
  /usr/bin/python3.12 tools/record_run.py --root "$STUDY_ROOT" --name "$RUN_NAME" --timeout 900 -- \
    "$STUDY_PY" -m uav_baselines.run_world --config "configs/${PROFILE}.json" \
    --world-root "$UAV_WORLD_ROOT" --out "evidence/$RUN_NAME" \
    --seed 44 --steps 512 --warmup 64 --num-envs 4 --horizon 200 --eval-horizon 128 --batch 64 --capacity 4096
done
