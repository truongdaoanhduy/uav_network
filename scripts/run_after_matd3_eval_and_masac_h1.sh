#!/usr/bin/env bash
# Continue a completed MATD3 H1 bank through evaluation and MASAC H1 on Vast GPU.
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
PY="${PY:-${PYTHON:-${REPO}/.venv/bin/python}}"
RUNS_ROOT="${RUNS_ROOT:-${REPO}/outputs/h1}"
PROFILE="${PROFILE:-production}"
OUTER_STEPS="${OUTER_STEPS:-12000}"
SESSION_CKPT_EVERY="${SESSION_CKPT_EVERY:-1000}"
DEVICE="${DEVICE:-cuda:0}"
MATD3_PID="${MATD3_PID:-}"
POLL_SEC="${POLL_SEC:-30}"
export PYTHONPATH="${REPO}:${REPO}/research/zhang_xue/src${PYTHONPATH:+:$PYTHONPATH}"
MATD3_DIR="${RUNS_ROOT}/v424_h1_box_tanh_bn_ema_h400_s100"
MASAC_DIR="${RUNS_ROOT}/v424_h1_masac_box_tanh_bn_ema_h400_s100"
EXTRA_FLAGS=()
if [[ "${WANDB_ONLINE:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--wandb-online --wandb-project "${WANDB_PROJECT:-uav_v425_baselines}")
  WANDB_ENTITY_VAL="${WANDB_ENTITY:-truongdaoanhduy-uit}"
  if [[ -n "$WANDB_ENTITY_VAL" ]]; then EXTRA_FLAGS+=(--wandb-entity "$WANDB_ENTITY_VAL"); fi
fi
if [[ -n "${HF_LOG_REPO:-}" ]]; then
  EXTRA_FLAGS+=(--hf-log-repo "$HF_LOG_REPO" --hf-log-visibility "${HF_LOG_VISIBILITY:-public}" --hf-sync-artifacts)
  if [[ "${CLEANUP_AFTER_HF_SYNC:-0}" == "1" ]]; then EXTRA_FLAGS+=(--cleanup-after-hf-sync); fi
fi
latest_bank_dir() {
  [[ -d "${1:-}" ]] || return 0
  find "$1" -maxdepth 3 -path "*/actor_bank/manifest.json" -printf "%T@ %h\n" 2>/dev/null     | sort -n | tail -n 1 | cut -d' ' -f2- || true
}
manifest_complete() {
  [[ -n "${1:-}" && -f "$1" ]] || return 1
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
MATD3_BANK=$(latest_bank_dir "$MATD3_DIR")
manifest_complete "${MATD3_BANK}/manifest.json" || {
  echo 'MATD3 actor bank is missing or incomplete; finish training first.' >&2
  exit 1
}
"$PY" -u -m scripts.presets.selected_v424 evaluate --algo matd3 --profile "$PROFILE"   --device "$DEVICE" --bank-dir "$MATD3_BANK"   --output-dir "${MATD3_DIR}/eval_pool4000" --compress-logs ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
MASAC_BANK=$(latest_bank_dir "$MASAC_DIR")
if ! manifest_complete "${MASAC_BANK}/manifest.json"; then
  RESUME_ARGS=()
  LATEST_SESSION=""
  if [[ -d "$MASAC_DIR" ]]; then
    LATEST_SESSION=$(find "$MASAC_DIR" -maxdepth 2 -name "session.pt" -printf "%T@ %p\n" 2>/dev/null       | sort -n | tail -n 1 | cut -d' ' -f2- || true)
  fi
  if [[ -n "$LATEST_SESSION" && -f "$LATEST_SESSION" ]]; then
    RESUME_ARGS+=(--resume-from "$LATEST_SESSION")
  fi
  "$PY" -u -m scripts.presets.selected_v424 train --algo masac --profile "$PROFILE"     --device "$DEVICE" --outer-steps "$OUTER_STEPS" --xy-mapping box_tanh     --checkpoint-dir "${MASAC_DIR}/ckpt" --save-full-checkpoint     --session-checkpoint-every "$SESSION_CKPT_EVERY" --compress-logs     ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
fi
MASAC_BANK=$(latest_bank_dir "$MASAC_DIR")
manifest_complete "${MASAC_BANK}/manifest.json" || {
  echo 'MASAC actor bank is incomplete; resume its session.pt before evaluation.' >&2
  exit 1
}
"$PY" -u -m scripts.presets.selected_v424 evaluate --algo masac --profile "$PROFILE"   --device "$DEVICE" --bank-dir "$MASAC_BANK"   --output-dir "${MASAC_DIR}/eval_pool4000" --compress-logs ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"}
echo 'Completed MATD3 evaluation, MASAC training and MASAC evaluation.'
