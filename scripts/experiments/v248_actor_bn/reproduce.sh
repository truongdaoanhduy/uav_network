#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out="${1:-$PWD/artifacts/v248_actor_bn}"
mkdir -p "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
unset UAV_V215_DISK_MODE UAV_V215_DISK_PENALTY_WEIGHT UAV_V215_DISK_PENALTY_SQUARED UAV_V218_ACCEL_MODE
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
for seed in 44 45; do
  p="$out/s$seed"
  echo "START $seed $(date -u +%FT%TZ)"
  "${PYTHON:-python}" -u scripts/gpu/run_v81_real_rollout.py --algorithm matd3 --matd3-actor-bn \
    --scenario research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml \
    --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml --baseline-mode canonical_continuous \
    --replay-action-mode raw --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0 \
    --seed "$seed" --envs 32 --steps 240 --batch-size 256 --learning-starts 1024 --uniform-warmup 1024 \
    --updates-per-step 1 --replay-capacity 8192 --log-interval 10 --eval-episodes 8 --eval-seed "$((10000+seed))" \
    --save-checkpoint "$p.pt" --output "$p.json" >"$p.log" 2>&1
  echo "DONE $seed $(date -u +%FT%TZ)"
done
