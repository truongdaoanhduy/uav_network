#!/usr/bin/env bash
# Pinned installation and short source check for V254/V255 clean snapshot.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
install=false; gpu=false; check=false; test_suite=false; dry_run=false
while (( $# )); do
  case "$1" in
    --install) install=true ;;
    --gpu) gpu=true; install=true ;;
    --check-only) check=true ;;
    --test) test_suite=true ;;
    --dry-run) dry_run=true ;;
    -h|--help)
      cat <<'HELP'
Usage: bash setup.sh [--install] [--gpu] [--check-only] [--test] [--dry-run]
  --install       Install pinned CPU requirements into .venv
  --gpu           Install pinned Vast/NVIDIA requirements into .venv
  --check-only    Validate imports and V254 scenario config
  --test          Run selected repository regression tests
  --dry-run       Display actions without creating or changing files
No arguments run only --check-only; installation is always explicit.
HELP
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if ! "$install" && ! "$check" && ! "$test_suite"; then check=true; fi
requirements_profile=requirements-sandbox.txt
if "$gpu"; then requirements_profile=requirements-vast.txt; fi
if "$dry_run"; then
  echo "PLAN: profile=$requirements_profile install=$install check=$check test=$test_suite"
  exit 0
fi
python_bin="${PYTHON:-python3}"
if "$install"; then
  if ! "$python_bin" -c 'import sys; v=sys.version_info[:2]; gpu=sys.argv[1]=="gpu"; ok=(v==(3,10)) if gpu else ((3,10)<=v<=(3,12)); sys.exit(0 if ok else 1)' "$(if "$gpu"; then echo gpu; else echo cpu; fi)"; then
    echo "Python mismatch: GPU requires 3.10, CPU requires 3.10–3.12" >&2
    exit 2
  fi
  if [[ -d "$root/.venv" ]]; then
    echo ".venv exists; create a separate clean environment for $requirements_profile" >&2
    exit 2
  fi
  "$python_bin" -m venv "$root/.venv"
  python_bin="$root/.venv/bin/python"
  "$python_bin" -m pip install -r "$root/$requirements_profile"
  "$python_bin" -m pip check
elif [[ -x "$root/.venv/bin/python" && -z "${PYTHON:-}" ]]; then
  python_bin="$root/.venv/bin/python"
fi
export PYTHONPATH="$root:$root/research/zhang_xue/src"
if "$check"; then
  "$python_bin" - <<'PY'
from pathlib import Path
from uav_network.algorithms.baselines.matd3_actor_hidden_bn import MATD3ActorHiddenBN
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
p = Path("research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml")
config = load_scenario(p)
assert (config.num_uavs, config.num_targets, config.num_buildings, config.num_blackouts) == (6, 40, 20, 7)
print("Active V254/V255 import and config: PASS (not a GPU training run)")
PY
  "$python_bin" scripts/maintenance/verify_source_manifests.py --check
fi
if "$test_suite"; then "$python_bin" -m pytest -q tests; fi
