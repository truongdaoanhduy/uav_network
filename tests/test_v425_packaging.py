"""Fresh releases must build every editable project in both runtime profiles."""
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def test_scenario_package_builds_and_includes_active_world(tmp_path):
    project = tmp_path / 'scenario'
    shutil.copytree(ROOT / 'research/zhang_xue', project,
                    ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
    output = tmp_path / 'wheels'
    result = subprocess.run(
        [sys.executable, '-m', 'pip', 'wheel', '--no-deps',
         '--no-build-isolation', '--wheel-dir', str(output), str(project)],
        capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    wheels = list(output.glob('zhang_xue_seven_radio_scenario-*.whl'))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as wheel:
        assert 'zhang_xue/gpu/mission_v79.py' in wheel.namelist()
