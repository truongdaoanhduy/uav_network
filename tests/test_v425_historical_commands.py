"""Retired GPU entrypoints stop before loading historical worlds or training."""
from pathlib import Path
import subprocess
import sys
import pytest


@pytest.mark.parametrize('name', [
    'run_v81_real_rollout.py', 'train_fullflow.py',
    'train_fullflow_v331.py', 'train_fullflow_v332.py', 'train_fullflow_v333.py',
    'train_fullflow_v334.py', 'train_fullflow_v336.py',
    'run_v282_zhang_root_learned_comm.py', 'run_v283_zhang_force_learned_comm.py',
    'run_v284_zhang_reward_no_shield.py', 'run_v286_zhang_eq26_obstacles.py',
])
def test_retired_commands_direct_users_to_selected_v424(name):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root/'scripts/gpu'/name), '--help'],
                            cwd=root, capture_output=True, text=True, timeout=20)
    assert result.returncode == 2, result.stdout + result.stderr
    assert 'retired' in result.stderr
    assert 'python -m scripts.presets.selected_v424' in result.stderr
