#!/usr/bin/env bash
# V255 MATD3 Actor: exactly two BatchNorm1d hidden layers; FP32.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out="${1:-$PWD/artifacts/v255_matd3_actor_hidden_bn}"
mkdir -p "$out"
export PYTHONPATH=".:src:research/zhang_xue/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
unset UAV_V215_DISK_MODE UAV_V215_DISK_PENALTY_WEIGHT UAV_V215_DISK_PENALTY_SQUARED UAV_V218_ACCEL_MODE
for seed in 44 45; do
  prefix="$out/v255_s${seed}_rooftop"
  "${PYTHON:-python}" -u scripts/gpu/run_v81_real_rollout.py \
    --algorithm matd3 --matd3-actor-hidden-bn \
    --scenario research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml \
    --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml \
    --baseline-mode canonical_continuous --replay-action-mode raw \
    --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 \
    --seed "$seed" --envs 1024 --steps 160 --batch-size 2048 \
    --learning-starts 1024 --updates-per-step 1 --replay-capacity 16384 \
    --log-interval 32 --eval-episodes 4 --eval-seed "$((10000+seed))" \
    --save-checkpoint "$prefix.pt" --output "$prefix.json" > "$prefix.log" 2>&1
  echo "V255 completed seed=$seed output=$prefix.json"
done
