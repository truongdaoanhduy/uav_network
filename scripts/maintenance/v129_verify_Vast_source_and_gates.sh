#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
PY="${PYTHON:-python}"
"$PY" - <<'PYCODE'
from pathlib import Path
import zhang_xue.gpu.kernels.mission_v79_kernels as k
root=Path.cwd()
expect=(root/'research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py').resolve()
print('ACTUAL_IMPORTED_SOURCE',Path(k.__file__).resolve())
assert Path(k.__file__).resolve() == expect, 'STALE PACKAGE: refuse misleading test'
PYCODE
"$PY" scripts/maintenance/verify_source_manifests.py --check
"$PY" scripts/maintenance/check_project_policy.py --scope full
"$PY" -m pytest -q tests/ research/zhang_xue/tests/
"$PY" scripts/gpu/v129_g07_terminal_ds_cuda_contract.py --output outputs/v129_full_scenario_audit/V129_G07_CUDA_ACTUAL.json
# Run 4096×900 CUDA workload only if requested: it costs GPU time.
# "$PY" scripts/gpu/v121_uninterrupted_cuda_gate.py --scenario research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml --envs 4096 --steps 900 --seed 44 --motion gentle_patrol --output outputs/v129_full_scenario_audit/GPU_4096X900_ACTUAL.json
