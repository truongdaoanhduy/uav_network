#!/usr/bin/env bash
# Kaggle 2xT4 single-algorithm-per-session runner:
#   - 1 algorithm per session (ALGO=matd3, masac, maddpg, mappo, or facmac) for ~20 GB disk safety
#   - Dual-GPU 2xT4 utilization:
#       * Training on DEVICE (cuda:0) + non-blocking Async Val100 on secondary GPU (cuda:1) via ASYNC_EVAL_DEVICE=auto
#       * Remaining Val100 & Top20 waves dispatched concurrently across both GPUs via GPU_DEVICES=auto
#       * Automatic graceful fallback to 1 GPU when only 1 CUDA device is present
#   - Persistent WARP_CACHE_PATH across training + eval to avoid kernel recompilation
#   - HuggingFace PUBLIC repo = single source of truth (logs + checkpoints + actor_bank + eval JSON)
#   - W&B Online = scalar-only comparison plots (no heavy logs/artifacts)
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${PY:-python3}"
ALGO="${ALGO:-matd3}"
SEED="${SEED:-44}"
PROFILE="${PROFILE:-production}"
TARGET_EPISODES="${TARGET_EPISODES:-40000}"
OUTER_STEPS="${OUTER_STEPS:-}"
SESSION_CKPT_EVERY="${SESSION_CKPT_EVERY:-4000}"
DEVICE="${DEVICE:-cuda:0}"
GPU_DEVICES="${GPU_DEVICES:-auto}"
ASYNC_EVAL_DEVICE="${ASYNC_EVAL_DEVICE:-auto}"
WORK_ROOT="${WORK_ROOT:-/kaggle/working/uav_v424}"
RUN_NAME="${RUN_NAME:-v425_h200_ep40k_s50_st4_${ALGO}_seed${SEED}}"
HF_LOG_REPO="${HF_LOG_REPO:-duy95/uav_v425_baselines}"
HF_RUN_PREFIX="${HF_RUN_PREFIX:-}"
RESUME_FROM_HF="${RESUME_FROM_HF:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
RUN_EVAL="${RUN_EVAL:-1}"
WANDB_ONLINE="${WANDB_ONLINE:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-uav_v425_baselines}"
WANDB_ENTITY="${WANDB_ENTITY:-truongdaoanhduy-uit}"
KAGGLE_ACCOUNT="${KAGGLE_ACCOUNT:-}"
ALGO_UPPER="${ALGO^^}"
RUN_STAMP="$(date +%m%d-%H%M)"
if [[ -z "${WANDB_RUN_NAME:-}" ]]; then
  if [[ -n "$KAGGLE_ACCOUNT" ]]; then
    WANDB_RUN_NAME="${ALGO_UPPER}-${KAGGLE_ACCOUNT}-${RUN_STAMP}"
  else
    WANDB_RUN_NAME="${ALGO_UPPER}-S${SEED}-${RUN_STAMP}"
  fi
fi
export KAGGLE_ACCOUNT WANDB_RUN_NAME

export PYTHONPATH="${REPO}:${REPO}/research/zhang_xue/src${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${WORK_ROOT}/.warp_cache}"
mkdir -p "${WARP_CACHE_PATH}"

CKPT_DIR="${WORK_ROOT}/${RUN_NAME}/ckpt"
EVAL_DIR="${WORK_ROOT}/${RUN_NAME}/eval_pool4000"
mkdir -p "${WORK_ROOT}/${RUN_NAME}"

EXTRA_FLAGS=(
  --compress-logs
  --hf-log-repo "$HF_LOG_REPO"
  --hf-log-visibility public
  --hf-sync-artifacts
  --cleanup-after-hf-sync
)
HF_BASE_PREFIX="${HF_RUN_PREFIX:-runs/${RUN_NAME}}"
HF_BASE_PREFIX="${HF_BASE_PREFIX%/}"
TRAIN_HF_PREFIX="${HF_BASE_PREFIX}/ckpt"
EVAL_HF_PREFIX="${HF_BASE_PREFIX}/eval_pool4000"
if [[ "$WANDB_ONLINE" == "1" ]]; then
  EXTRA_FLAGS+=(--wandb-online --wandb-project "$WANDB_PROJECT")
  if [[ -n "$WANDB_ENTITY" ]]; then
    EXTRA_FLAGS+=(--wandb-entity "$WANDB_ENTITY")
  fi
fi

TRAIN_RESUME=()
if [[ -f "${CKPT_DIR}/session.pt" ]]; then
  TRAIN_RESUME+=(--resume-from "${CKPT_DIR}/session.pt")
elif [[ "$RESUME_FROM_HF" == "1" ]]; then
  TRAIN_RESUME+=(--resume-from-hf "$HF_LOG_REPO")
fi

STOP_ARGS=()
if [[ -n "$TARGET_EPISODES" ]]; then
  STOP_ARGS+=(--target-episodes "$TARGET_EPISODES")
fi
if [[ -n "$OUTER_STEPS" ]]; then
  STOP_ARGS+=(--outer-steps "$OUTER_STEPS")
fi

cd "$REPO"
if [[ "$EVAL_ONLY" == "1" ]]; then
  echo "[Kaggle V424] EVAL_ONLY=1: Fetching actor_bank & precomputed_val_v425 from HF ${HF_LOG_REPO}/${TRAIN_HF_PREFIX} -> ${CKPT_DIR}"
  "$PY" - "$HF_LOG_REPO" "$TRAIN_HF_PREFIX" "$CKPT_DIR" "$RUN_NAME" <<'PYEOF'
import json, os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

repo_id, prefix, dest, run_name = sys.argv[1], sys.argv[2].strip('/'), Path(sys.argv[3]), sys.argv[4]
token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
try:
    ptr_file = hf_hub_download(
        repo_id=repo_id, repo_type='dataset',
        filename=f'runs/{run_name}/LATEST_SESSION.json', token=token,
    )
    ptr_prefix = str(json.loads(Path(ptr_file).read_text(encoding='utf8')).get('prefix', '')).strip('/')
    if ptr_prefix:
        prefix = ptr_prefix
        print(f'[Kaggle V424] Resolved LATEST_SESSION.json prefix: {prefix}')
except Exception:
    pass
stage = dest.parent / '_hf_eval_stage'
if stage.exists():
    shutil.rmtree(stage)
snapshot_download(
    repo_id=repo_id, repo_type='dataset', local_dir=str(stage), token=token,
    allow_patterns=[
        f'{prefix}/actor_bank/**',
        f'{prefix}/top20_bank/**',
        f'{prefix}/precomputed_val_v425/**',
        f'{prefix}/v424_runtime_contract.json',
        f'{prefix}/wandb_three_sections_run.json',
    ],
)
src = stage / prefix
if not src.exists():
    shutil.rmtree(stage, ignore_errors=True)
    raise SystemExit(f'ERROR: No artifacts downloaded from HF under prefix {prefix!r}')
dest.mkdir(parents=True, exist_ok=True)
for item in src.iterdir():
    target = dest / item.name
    if target.exists():
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    shutil.move(str(item), str(target))
shutil.rmtree(stage, ignore_errors=True)
print(f'[Kaggle V424] Downloaded actor_bank ready at {dest / "actor_bank"}')
PYEOF
  RUN_EVAL=1
  EVAL_EXTRA_FLAGS=(--allow-telemetry-source-drift)
else
  EVAL_EXTRA_FLAGS=()
  echo "[Kaggle V424] Training ALGO=${ALGO} RUN=${WANDB_RUN_NAME} ACCOUNT=${KAGGLE_ACCOUNT:-local} TARGET_EPISODES=${TARGET_EPISODES:-unset} DEVICE=${DEVICE} ASYNC_EVAL_DEVICE=${ASYNC_EVAL_DEVICE} HF=${HF_LOG_REPO}/${TRAIN_HF_PREFIX} (PUBLIC)"
  "$PY" -u -m scripts.presets.selected_v424 train \
    --algo "$ALGO" \
    --seed "$SEED" \
    --profile "$PROFILE" \
    --device "$DEVICE" \
    --async-eval-device "$ASYNC_EVAL_DEVICE" \
    ${STOP_ARGS[@]+"${STOP_ARGS[@]}"} \
    --xy-mapping box_tanh \
    --checkpoint-dir "$CKPT_DIR" \
    --save-full-checkpoint \
    --session-checkpoint-every "$SESSION_CKPT_EVERY" \
    --hf-run-prefix "$TRAIN_HF_PREFIX" \
    ${TRAIN_RESUME[@]+"${TRAIN_RESUME[@]}"} \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
fi

if [[ "$RUN_EVAL" == "1" ]]; then
  # Resolve latest actor_bank (including forked resume directories if any).
  BANK_DIR=""
  if [[ "$EVAL_ONLY" == "1" && -f "${CKPT_DIR}/actor_bank/manifest.json" ]]; then
    BANK_DIR="${CKPT_DIR}/actor_bank"
  elif [[ -d "${WORK_ROOT}/${RUN_NAME}" ]]; then
    BANK_DIR=$(find "${WORK_ROOT}/${RUN_NAME}" -maxdepth 4 -path "*/actor_bank/manifest.json" ! -path "${WORK_ROOT}/${RUN_NAME}/*_hf_resume_stage*" ! -path "${WORK_ROOT}/${RUN_NAME}/*_hf_eval_stage*" \
      -printf "%T@ %h\n" 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)
  fi
  if [[ -z "$BANK_DIR" ]]; then
    echo "ERROR: Could not locate actor_bank/manifest.json" >&2
    exit 1
  fi
  BANK_COMPLETE=$("$PY" -c "import json, sys; print('1' if json.load(open(sys.argv[1])).get('complete') else '0')" "${BANK_DIR}/manifest.json")
  if [[ "$BANK_COMPLETE" != "1" ]]; then
    echo "[Kaggle V424] Training paused/interrupted before TARGET_EPISODES (actor_bank incomplete); skipping Eval. Resume next session with RESUME_FROM_HF=1."
    exit 0
  fi
  echo "[Kaggle V424] Evaluating actor_bank=${BANK_DIR} -> ${EVAL_DIR} GPU_DEVICES=${GPU_DEVICES} (HF=${HF_LOG_REPO}/${EVAL_HF_PREFIX})"
  "$PY" -u -m scripts.presets.selected_v424 evaluate \
    --algo "$ALGO" \
    --profile "$PROFILE" \
    --device "$DEVICE" \
    --gpu-devices "$GPU_DEVICES" \
    --bank-dir "$BANK_DIR" \
    --output-dir "$EVAL_DIR" \
    --hf-run-prefix "$EVAL_HF_PREFIX" \
    ${EVAL_EXTRA_FLAGS[@]+"${EVAL_EXTRA_FLAGS[@]}"} \
    ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
fi

echo "[Kaggle V424] Completed ALGO=${ALGO} and synced all artifacts to HF PUBLIC (${HF_LOG_REPO})."
