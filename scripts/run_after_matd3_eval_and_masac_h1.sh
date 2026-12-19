#!/usr/bin/env bash
# Continue a completed MATD3 H1 bank through evaluation and MASAC H1.
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${PY:-${PYTHON:-${REPO}/.venv/bin/python}}"
RUNS_ROOT="${RUNS_ROOT:-${REPO}/outputs/h1}"
OUTER_STEPS="${OUTER_STEPS:-12000}"
DEVICE="${DEVICE:-cuda:0}"
MATD3_PID="${MATD3_PID:-}"
POLL_SEC="${POLL_SEC:-30}"
export PYTHONPATH="${REPO}:${REPO}/research/zhang_xue/src${PYTHONPATH:+:$PYTHONPATH}"
MATD3_DIR="${RUNS_ROOT}/v424_h1_box_tanh_bn_ema_h400_s100"
MASAC_DIR="${RUNS_ROOT}/v424_h1_masac_box_tanh_bn_ema_h400_s100"
EXTRA_FLAGS=()
if [[ "${WANDB_ONLINE:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--wandb-online --wandb-project "${WANDB_PROJECT:-uav-v424}")
  if [[ -n "${WANDB_ENTITY:-}" ]]; then EXTRA_FLAGS+=(--wandb-entity "$WANDB_ENTITY"); fi
fi
if [[ -n "${HF_LOG_REPO:-}" ]]; then
  EXTRA_FLAGS+=(--hf-log-repo "$HF_LOG_REPO" --hf-log-visibility "${HF_LOG_VISIBILITY:-private}")
fi
manifest_complete() {
  [[ -f "$1" ]] || return 1
  "$PY" - "$1" <<'PYEOF'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("complete") is True else 1)
PYEOF
}
cd "$REPO"
if [[ -n "$MATD3_PID" ]]; then
  [[ "$MATD3_PID" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid MATD3_PID' >&2; exit 2; }
  while kill -0 "$MATD3_PID" 2>/dev/null; do sleep "$POLL_SEC"; done
fi
manifest_complete "${MATD3_DIR}/ckpt/actor_bank/manifest.json" || {
  echo 'MATD3 actor bank is missing or incomplete; finish training first.' >&2
  exit 1
}
# Invoke the idempotent evaluator every time: it verifies saved result hashes.
"$PY" -u -m scripts.presets.selected_v424 evaluate --algo matd3 --profile production \
  --device "$DEVICE" --bank-dir "${MATD3_DIR}/ckpt/actor_bank" \
  --output-dir "${MATD3_DIR}/eval_pool4000" --compress-logs "${EXTRA_FLAGS[@]}"
if ! manifest_complete "${MASAC_DIR}/ckpt/actor_bank/manifest.json"; then
  RESUME_ARGS=()
  if [[ -f "${MASAC_DIR}/ckpt/session.pt" ]]; then
    RESUME_ARGS+=(--resume-from "${MASAC_DIR}/ckpt/session.pt")
  fi
  "$PY" -u -m scripts.presets.selected_v424 train --algo masac --profile production \
    --device "$DEVICE" --outer-steps "$OUTER_STEPS" --xy-mapping box_tanh \
    --checkpoint-dir "${MASAC_DIR}/ckpt" --save-full-checkpoint --compress-logs \
    "${RESUME_ARGS[@]}" "${EXTRA_FLAGS[@]}"
fi
manifest_complete "${MASAC_DIR}/ckpt/actor_bank/manifest.json" || {
  echo 'MASAC actor bank is incomplete; resume its session.pt before evaluation.' >&2
  exit 1
}
"$PY" -u -m scripts.presets.selected_v424 evaluate --algo masac --profile production \
  --device "$DEVICE" --bank-dir "${MASAC_DIR}/ckpt/actor_bank" \
  --output-dir "${MASAC_DIR}/eval_pool4000" --compress-logs "${EXTRA_FLAGS[@]}"
echo 'Completed MATD3 evaluation, MASAC training and MASAC evaluation.'
