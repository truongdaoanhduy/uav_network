#!/usr/bin/env bash
# V128 reproduction on a CUDA-enabled Vast host. Does not start RL training.
set -euo pipefail
: "${PYTHON_BIN:=python}"
: "${V128_OUT:=${PWD}/outputs/v128_scenario_first/reproduction}"
mkdir -p "$V128_OUT"
if [[ ! -d research/zhang_xue/src || ! -f research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml ]]; then
    echo 'ERROR: execute from project source root.' >&2
    exit 2
fi
export PYTHONPATH="${PWD}/research/zhang_xue/src:${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
"$PYTHON_BIN" - <<'PY'
import torch
import warp as wp
if not torch.cuda.is_available() or not wp.is_cuda_available():
    raise SystemExit('CUDA PyTorch/Warp not available; stopping before GPU gate')
print('CUDA_READY',torch.cuda.get_device_name(0),torch.__version__,wp.__version__)
PY
"$PYTHON_BIN" scripts/maintenance/verify_source_manifests.py --check \
    > "$V128_OUT/manifest.log" 2>&1
"$PYTHON_BIN" scripts/maintenance/check_project_policy.py --scope full \
    > "$V128_OUT/policy.log" 2>&1
"$PYTHON_BIN" -m pytest -q \
    tests/test_v128_scenario_evidence_contracts.py \
    tests/test_v127_bugfixes_and_consolidation.py \
    tests/test_v124_ds_gpu_cooldown.py \
    tests/test_v120_conflict_resolution_gates.py \
    tests/test_v121_network_parity.py \
    tests/test_v122_scenario_fixes_and_gates.py \
    | tee "$V128_OUT/targeted_pytest.log"
"$PYTHON_BIN" scripts/gpu/v121_uninterrupted_cuda_gate.py \
    --scenario research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml \
    --envs 4096 --steps 900 --seed 44 --motion gentle_patrol \
    --output "$V128_OUT/cuda_4096x900_uninterrupted.json" \
    | tee "$V128_OUT/cuda_4096x900_uninterrupted.log"
"$PYTHON_BIN" scripts/maintenance/v128_scenario_evidence_gate.py \
    --output "$V128_OUT/v128_scientific_status.json"
echo 'V128 GATES DONE: scientific scenarios remain NOT FROZEN; no RL trained.'
