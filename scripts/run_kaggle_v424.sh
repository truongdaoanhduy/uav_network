#!/usr/bin/env bash
# Kaggle 2xT4 single-algorithm-per-session runner:
#   - 1 algorithm per session (ALGO=matd3 or ALGO=masac) for ~20 GB disk safety
#   - HuggingFace PUBLIC repo = single source of truth (logs + checkpoints + actor_bank + eval JSON)
#   - W&B Online = scalar-only comparison plots (no heavy logs/artifacts)
#   - Periodic session.pt checkpointing + auto-resume from HF Public + safe local disk cleanup
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${PY:-python3}"
ALGO="${ALGO:-matd3}"
PROFILE="${PROFILE:-production}"
OUTER_STEPS="${OUTER_STEPS:-12000}"
SESSION_CKPT_EVERY="${SESSION_CKPT_EVERY:-1000}"
DEVICE="${DEVICE:-cuda:0}"
WORK_ROOT="${WORK_ROOT:-/kaggle/working/uav_v424}"
RUN_NAME="${RUN_NAME:-v424_${ALGO}_seed44}"
HF_LOG_REPO="${HF_LOG_REPO:-duy95/uav_network}"
HF_RUN_PREFIX="${HF_RUN_PREFIX:-}"
RESUME_FROM_HF="${RESUME_FROM_HF:-0}"
RUN_EVAL="${RUN_EVAL:-1}"
WANDB_ONLINE="${WANDB_ONLINE:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-uav_search_target}"
WANDB_ENTITY="${WANDB_ENTITY:-truongdaoanhduy-uit}"

export PYTHONPATH="${REPO}:${REPO}/research/zhang_xue/src${PYTHONPATH:+:$PYTHONPATH}"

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

cd "$REPO"
echo "[Kaggle V424] Training ALGO=${ALGO} OUTER_STEPS=${OUTER_STEPS} HF=${HF_LOG_REPO}/${TRAIN_HF_PREFIX} (PUBLIC)"
"$PY" -u -m scripts.presets.selected_v424 train \
  --algo "$ALGO" \
  --profile "$PROFILE" \
  --device "$DEVICE" \
  --outer-steps "$OUTER_STEPS" \
  --xy-mapping box_tanh \
  --checkpoint-dir "$CKPT_DIR" \
  --save-full-checkpoint \
  --session-checkpoint-every "$SESSION_CKPT_EVERY" \
  --hf-run-prefix "$TRAIN_HF_PREFIX" \
  "${TRAIN_RESUME[@]}" \
  "${EXTRA_FLAGS[@]}"

if [[ "$RUN_EVAL" == "1" ]]; then
  # Resolve latest actor_bank (including forked resume directories if any).
  BANK_DIR=""
  if [[ -d "${WORK_ROOT}/${RUN_NAME}" ]]; then
    BANK_DIR=$(find "${WORK_ROOT}/${RUN_NAME}" -maxdepth 3 -path "*/actor_bank/manifest.json" \
      -printf "%T@ %h\n" 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2- || true)
  fi
  if [[ -z "$BANK_DIR" ]]; then
    echo "ERROR: Could not locate actor_bank/manifest.json" >&2
    exit 1
  fi
  BANK_COMPLETE=$("$PY" -c "import json, sys; print('1' if json.load(open(sys.argv[1])).get('complete') else '0')" "${BANK_DIR}/manifest.json")
  if [[ "$BANK_COMPLETE" != "1" ]]; then
    echo "[Kaggle V424] Training paused/interrupted before OUTER_STEPS (actor_bank incomplete); skipping Eval. Resume next session with RESUME_FROM_HF=1."
    exit 0
  fi
  echo "[Kaggle V424] Evaluating actor_bank=${BANK_DIR} -> ${EVAL_DIR} (HF=${HF_LOG_REPO}/${EVAL_HF_PREFIX})"
  "$PY" -u -m scripts.presets.selected_v424 evaluate \
    --algo "$ALGO" \
    --profile "$PROFILE" \
    --device "$DEVICE" \
    --bank-dir "$BANK_DIR" \
    --output-dir "$EVAL_DIR" \
    --hf-run-prefix "$EVAL_HF_PREFIX" \
    "${EXTRA_FLAGS[@]}"
fi

echo "[Kaggle V424] Completed ALGO=${ALGO} and synced all artifacts to HF PUBLIC (${HF_LOG_REPO})."
