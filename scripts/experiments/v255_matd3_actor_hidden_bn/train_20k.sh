#!/usr/bin/env bash
# V255 20,000 completed-episode run; each episode has a maximum of 1,200 steps.
# Experimental: model-only validation snapshots; full-state BN resume is NOT supported.
set -euo pipefail
cd "$(dirname "$0")/../../.."

out="${1:-$PWD/outputs/v255_actor_bn_20k_episodes}"
seeds="${V255_SEEDS:-44}"
mkdir -p "$out"
export PYTHONPATH=".:src:research/zhang_xue/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
unset UAV_V215_DISK_MODE UAV_V215_DISK_PENALTY_WEIGHT UAV_V215_DISK_PENALTY_SQUARED UAV_V218_ACCEL_MODE

for seed in $seeds; do
  case "$seed" in
    44|45) ;;
    *) echo "Unsupported seed: $seed (use 44 or 45)" >&2; exit 2 ;;
  esac
  prefix="$out/v255_20kepisodes_s${seed}_rooftop"
  if [[ -e "$prefix.json" || -e "$prefix.progress.jsonl" || -e "$prefix.stdout.log" ]]; then
    echo "Refusing to overwrite an existing V255 run: $prefix" >&2
    exit 2
  fi
  cmd=(
    "${PYTHON:-python}" -u scripts/gpu/run_v81_real_rollout.py
    --algorithm matd3 --matd3-actor-hidden-bn
    --scenario research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml
    --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml
    --baseline-mode canonical_continuous --replay-action-mode raw
    --allow-experimental-physics --world-device cuda:0 --learner-device cuda:0
    --seed "$seed" --envs 1024 --steps 24000 --target-episodes 20000 --horizon 1200 --batch-size 2048
    --learning-starts 1024 --updates-per-step 1 --replay-capacity 16384
    --log-interval 100 --eval-interval 2000
    --validation-episodes 4 --validation-seed "$((20000+seed))"
    --save-validation-snapshots
    --eval-episodes 4 --eval-seed "$((10000+seed))"
    --save-checkpoint "$prefix.pt" --output "$prefix.json"
  )
  if [[ "${V255_DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    continue
  fi
  echo "RUNNING seed=$seed target_episodes=20000 horizon=1200 max_vector_steps=24000 envs=1024 batch=2048" >&2
  "${cmd[@]}" >"$prefix.stdout.log" 2>&1
  echo "COMPLETED seed=$seed result=$prefix.json" >&2
done
