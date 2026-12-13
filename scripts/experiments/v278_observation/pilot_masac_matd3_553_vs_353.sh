#!/usr/bin/env bash
# V278 non-production short GPU observation pilot. Does NOT replace frozen E1024/B2048/U4/R524288 full20k training.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if (( $# < 2 || $# > 4 ));then
  echo "Usage: bash $0 <masac|matd3> <full553|ds_lean353> [seed=44] [outdir]" >&2
  exit 2
fi
alg="$1"; mode="$2"; seed="${3:-44}"; outdir="${4:-$PWD/outputs/v278_short_obs_pilot}"
case "$alg" in masac|matd3);; *) echo "Unknown algorithm" >&2;exit 2;;esac
case "$mode" in full553|ds_lean353);; *) echo "Unknown observation mode" >&2;exit 2;;esac
mkdir -p "$outdir"
out="$outdir/v278_${alg}_${mode}_seed${seed}.json"
if [[ -e "$out" || -e "${out%.json}.progress.jsonl" ]];then echo "Refusing overwrite $out" >&2;exit 3;fi
export PYTHONPATH=.:src:research/zhang_xue/src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
extra=()
if [[ "$alg" == "matd3" ]];then extra+=(--matd3-actor-hidden-bn);fi
cmd=(python -u scripts/gpu/run_v81_real_rollout.py
  --algorithm "$alg" "${extra[@]}"
  --scenario research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml
  --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml
  --baseline-mode canonical_continuous --replay-action-mode raw --allow-experimental-physics
  --actor-observation-mode "$mode"
  --world-device cuda:0 --learner-device cuda:0
  --seed "$seed" --envs 32 --steps 384 --horizon 1000
  --batch-size 256 --learning-starts 1024 --replay-capacity 16384 --updates-per-step 1
  --log-interval 64 --eval-episodes 8 --eval-seed "$((10000+seed))" --output "$out")
if [[ "${V278_DRY_RUN:-0}" == "1" ]];then printf '%q ' "${cmd[@]}";printf '\n';exit 0;fi
"${cmd[@]}"
