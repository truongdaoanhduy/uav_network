"""The documented install checker must work from the retained slim checkout."""
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_setup_checks_the_active_preset_without_removed_legacy_entrypoints():
    result = subprocess.run(['bash', 'setup.sh', '--check-only'], cwd=ROOT,
                            env={**os.environ, 'PYTHON': sys.executable},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'V424_SELECTED_BASELINE_1' in result.stdout


def test_bare_setup_does_not_require_removed_data_preparation():
    result = subprocess.run(['bash', 'setup.sh', '--dry-run'], cwd=ROOT,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'data=false' in result.stdout
