#!/usr/bin/env bash
# V150 audited Vast bootstrap. Never installs NVIDIA drivers or runs production training.
set -euo pipefail
REPO="$(printenv UAV_REPO_DIR || printf /workspace/uav_network_v149_audit/source)"
ENV_DIR="$(printenv UAV_VENV_DIR || printf /workspace/uav_network_v149_audit/.venv)"
MODE=--verify
if [[ $# -gt 0 ]]; then MODE="$1"; fi
case "$MODE" in --install|--verify) ;; *) echo "Usage: $0 [--install|--verify]" >&2; exit 2;; esac
test -f "$REPO/requirements.txt" || { echo "Missing V149 repository under $REPO" >&2; exit 3; }
cd "$REPO"
EXPECTED_SCENARIO=3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5
EXPECTED_CANONICAL=b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135
sha_scenario="$(sha256sum research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml | cut -d' ' -f1)"
sha_algo="$(sha256sum uav_network/algorithms/baselines/canonical_continuous.py | cut -d' ' -f1)"
[[ "$sha_scenario" == "$EXPECTED_SCENARIO" ]] || { echo "V103 SHA changed"; exit 4; }
[[ "$sha_algo" == "$EXPECTED_CANONICAL" ]] || { echo "Canonical SHA changed"; exit 5; }
echo "FROZEN_SHA_PASS V103 and canonical"
echo "Driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
echo "Free disk: $(df -h /workspace | tail -1)"
echo "Available RAM: $(free -h | sed -n '2p')"
if [[ "$MODE" == "--install" ]]; then
  BASE_PYTHON="$(printenv UAV_BASE_PYTHON || printf /venv/main/bin/python)"
  test -x "$BASE_PYTHON"
  "$BASE_PYTHON" -m venv "$ENV_DIR"
  "$ENV_DIR/bin/python" -m pip install --no-input -r requirements.txt
  "$ENV_DIR/bin/python" -m pip install --no-input -e . -e research/zhang_xue
  # Do not use -e '.[gpu]': generic Warp pin can select CUDA13 binary on driver R550.
  "$ENV_DIR/bin/python" -m pip install --no-input 'wandb>=0.18,<1' 'huggingface_hub>=0.25,<2'
fi
PY="$ENV_DIR/bin/python"
test -x "$PY"
"$PY" -m pip check
"$PY" scripts/maintenance/verify_source_manifests.py --check
"$PY" - <<'PY'
import os,importlib.metadata as im
import torch,warp as wp,numpy
print("TORCH",torch.__version__,"TORCH_CUDA_BUILD",torch.version.cuda)
print("WARP",im.version("warp-lang"),"NUMPY",numpy.__version__)
assert torch.cuda.is_available(), "torch CUDA unavailable"
wp.init()
assert wp.get_cuda_devices(), "Warp CUDA unavailable"
assert torch.isfinite(torch.rand((8,), device="cuda:0")).all()
assert im.version("warp-lang").endswith("+cu12"), "This R550 host requires +cu12 Warp compatibility wheel"
print("GPU_SMOKE_PASS",torch.cuda.get_device_name(0))
print("WANDB_API_KEY_PRESENT",bool(os.environ.get("WANDB_API_KEY")))
print("HF_TOKEN_PRESENT",bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")))
PY
echo "BOOTSTRAP_VERIFICATION_PASS"
echo "No production training, no checkpoint writing, no cloud upload."
