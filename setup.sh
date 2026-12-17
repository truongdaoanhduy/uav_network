#!/usr/bin/env bash
# Single entry point for ALL source packages, data, tests and optional Warp preflight.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
cd "$root"
install=false; check_only=false; prepare_data=false; test_all=false; cpu_gate=false; cpu_gate_datamule=false; cpu_gate_v67=false; qa=false
gpu_gate=false; gpu_packet_gate=false; gpu=false; dry_run=false; with_extras=false
seed=44; episodes=4
while (( $# )); do
  case "$1" in
    --install) install=true ;;
    --gpu) gpu=true; install=true ;;
    --with-extras) with_extras=true; install=true ;;
    --check-only) check_only=true ;;
    --prepare-data) prepare_data=true ;;
    --test) test_all=true ;;
    --cpu-gate) cpu_gate=true ;;
    --cpu-gate-datamule) cpu_gate_datamule=true ;;
    --cpu-gate-v67) cpu_gate_v67=true ;;
    --gpu-gate) gpu_gate=true ;;
    --gpu-packet-gate) gpu_packet_gate=true ;;
    --qa) qa=true ;;
    --dry-run) dry_run=true ;;
    --seed) shift; seed="${1:?missing seed}" ;;
    --episodes) shift; episodes="${1:?missing episodes}" ;;
    -h|--help)
      echo 'Usage: bash setup.sh [--install] [--gpu] [--with-extras] [--prepare-data] [--check-only] [--test] [--cpu-gate] [--cpu-gate-datamule] [--cpu-gate-v67] [--gpu-gate] [--gpu-packet-gate] [--qa] [--dry-run] [--seed N] [--episodes N]'
      exit 0 ;;
    *) echo "Unknown setup option: $1" >&2; exit 2 ;;
  esac
  shift
done
if ! "$install" && ! "$check_only" && ! "$prepare_data" && ! "$test_all" && ! "$cpu_gate" && ! "$cpu_gate_datamule" && ! "$cpu_gate_v67" && ! "$gpu_gate" && ! "$gpu_packet_gate" && ! "$qa"; then
  install=true; check_only=true; prepare_data=true
fi
requirements_profile=requirements/cpu.txt
if "$gpu"; then requirements_profile=requirements.txt; fi
if "$dry_run"; then
  echo "PLAN: pinned requirements profile: $requirements_profile (no installs in dry-run)."
  echo "PLAN: optional requirements/extras.txt requested=$with_extras."
  echo "PLAN: V421 GPU gate: E1024/replay1M full boundary/batch2048/UTD4; QA checks locks, manifests and full CPU regression."
  echo 'PLAN: algorithm core + seven-radio package install (only when requested), local synthetic data, optional tests and CPU gates.'
  echo 'PLAN: no external dataset required; optional HTTPS sources require SHA-256; outputs ignored by Git.'
  echo "PLAN: install=$install gpu=$gpu check=$check_only data=$prepare_data tests=$test_all cpu_gate=$cpu_gate cpu_gate_datamule=$cpu_gate_datamule cpu_gate_v67=$cpu_gate_v67 gpu_gate=$gpu_gate gpu_packet_gate=$gpu_packet_gate qa=$qa seed=$seed episodes=$episodes"
  exit 0
fi
python_bin="${PYTHON:-python3}"
if "$install"; then
  # Warp 1.20.1 requires Python 3.11; these runtime profiles are tested on 3.11–3.12.
  if ! "$python_bin" -c 'import sys; v=sys.version_info[:2]; sys.exit(0 if (3,11)<=v<=(3,12) else 1)'; then
    echo "Python version unsupported for $requirements_profile: use Python 3.11–3.12." >&2
    exit 2
  fi
  "$python_bin" -m venv "$root/.venv"
  python_bin="$root/.venv/bin/python"
  "$python_bin" -m pip install -r "$root/$requirements_profile"
  if "$with_extras"; then "$python_bin" -m pip install -r "$root/requirements/extras.txt"; fi
elif [[ -x "$root/.venv/bin/python" ]] && [[ -z "${PYTHON:-}" ]]; then
  python_bin="$root/.venv/bin/python"
fi
export PYTHONPATH="$root:$root/research/zhang_xue/src:$root/baselines/matd3_masac/src"
if "$check_only"; then
  "$python_bin" scripts/maintenance/check_active_baseline_v420.py
  "$python_bin" scripts/maintenance/check_project_policy.py --scope full
fi
if "$prepare_data"; then
  "$python_bin" scripts/data/prepare_data.py --seed "$seed" --episodes "$episodes"
fi
if "$qa"; then
  "$python_bin" scripts/maintenance/verify_scenario_lock_v420.py --check
  "$python_bin" scripts/maintenance/verify_scenario_lock_v421.py --check
  "$python_bin" scripts/maintenance/verify_symbol_bindings_v421.py --check
  "$python_bin" scripts/maintenance/verify_source_manifests.py --check
fi
if "$test_all" || "$qa"; then
  mkdir -p "$root/outputs/setup"
  uav_cpu_gate_dir="$(mktemp -d "$root/outputs/setup/full_cpu.XXXXXX")"
  "$python_bin" scripts/maintenance/run_full_regression_v417.py --output "$uav_cpu_gate_dir"
fi
if "$cpu_gate"; then
  for algo in matd3 masac; do
    "$python_bin" research/zhang_xue/scripts/v61_cpu_actor_learning_gate.py \
      --algorithm "$algo" --seed "$seed" --transitions 4 \
      --learner-config "configs/learners/${algo}_cpu_gate.yaml" \
      --scenario-config research/zhang_xue/configs/scenario_7radio.yaml
  done
fi
if "$cpu_gate_datamule"; then
  for algo in matd3 masac; do
    "$python_bin" research/zhang_xue/scripts/v61_cpu_actor_learning_gate.py \
      --algorithm "$algo" --seed "$seed" --transitions 4 \
      --learner-config "configs/learners/${algo}_cpu_gate.yaml" \
      --scenario-config research/zhang_xue/configs/scenario_v66_datamule_1km.yaml
  done
fi
if "$cpu_gate_v67"; then
  for algo in matd3 masac; do
    "$python_bin" research/zhang_xue/scripts/v61_cpu_actor_learning_gate.py \
      --algorithm "$algo" --seed "$seed" --transitions 4 \
      --learner-config "configs/learners/${algo}_cpu_gate.yaml" \
      --scenario-config research/zhang_xue/configs/scenario_v67_datamule_1km.yaml
  done
fi
if "$gpu_gate"; then
  mkdir -p "$root/outputs/setup"
  uav_gpu_gate_dir="$(mktemp -d "$root/outputs/setup/gpu_v421.XXXXXX")"
  for algo in matd3 masac; do
    "$python_bin" scripts/maintenance/verify_lossless_replay_cuda_v421.py \
      --algo "$algo" --device "${WARP_GATE_DEVICE:-cuda:0}" \
      --output "$uav_gpu_gate_dir/$algo.json"
  done
fi

if "$gpu_packet_gate"; then
  "$python_bin" scripts/gpu/warp_packet_cuda_gate.py --envs "${WARP_GATE_ENVS:-4}" --device "${WARP_GATE_DEVICE:-cuda:0}"
fi
