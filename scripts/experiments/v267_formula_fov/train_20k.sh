#!/usr/bin/env bash
# Kaggle dual T4 V267: MATD3 Actor-BN 20,000 completed episodes, H=1,200.
# V208 budget: compact exact FP32 replay 524288, B2048, U4, warmup 131072.

# Experimental: model-only validation snapshots; full-state BN resume is NOT supported.
set -euo pipefail
cd "$(dirname "$0")/../../.."

out="${1:-$PWD/outputs/v267_kaggle_t4_20k_episodes}"
world_device="${V267_WORLD_DEVICE:-cuda:0}"
learner_device="${V267_LEARNER_DEVICE:-cuda:1}"
seeds="${V267_SEEDS:-44}"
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
  prefix="$out/v267_20kepisodes_s${seed}_rooftop"
  if [[ -e "$prefix.json" || -e "$prefix.progress.jsonl" || -e "$prefix.stdout.log" ]]; then
    echo "Refusing to overwrite an existing V267 run: $prefix" >&2
    exit 2
  fi
  cmd=(
    "${PYTHON:-python}" -u scripts/gpu/run_v81_real_rollout.py
    --algorithm matd3 --matd3-actor-hidden-bn
    --scenario research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml
    --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml
    --baseline-mode canonical_continuous --replay-action-mode raw
    --allow-experimental-physics --world-device "$world_device" --learner-device "$learner_device"
    --seed "$seed" --envs 1024 --steps 24000 --target-episodes 20000 --horizon 1200 --batch-size 2048
    --learning-starts 131072 --updates-per-step 4 --replay-capacity 524288 --replay-backend cuda_compact_fp32
    --log-interval 100 --eval-interval 2000
    --validation-episodes 4 --validation-seed "$((20000+seed))"
    --save-validation-snapshots
    --eval-episodes 4 --eval-seed "$((10000+seed))"
    --save-checkpoint "$prefix.pt" --output "$prefix.json"
  )
  if [[ "${V267_DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    continue
  fi
  echo "RUNNING seed=$seed 20K episodes H1200 E1024 B2048 R524288 FP32 compact U4 warmup131072 $world_device -> $learner_device" >&2
  "${cmd[@]}" >"$prefix.stdout.log" 2>&1
  echo "COMPLETED seed=$seed result=$prefix.json" >&2
done
