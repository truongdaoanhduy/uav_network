"""CPU-only launcher contract tests; fake child output is not a CUDA smoke run."""
import json
from pathlib import Path
import sys

import pytest

from audit.v397_followup import run_cuda_world_warm_trial as launcher

ROOT = Path(__file__).resolve().parents[1]
EXACT = ROOT / 'audit/v397_followup/before/probe_world_startup_v396_f18d0de6.py'
HISTORICAL = ROOT / 'audit/v396_matd3_followup/clore_runtime_sources/probe_world_startup_v396.py'


def arguments(tmp_path, monkeypatch, content):
    trial = tmp_path / 'isolated_trial'
    cache = tmp_path / 'cache'
    trial.mkdir(); cache.mkdir()
    (trial / 'probe_world_startup_v396.py').write_bytes(content)
    prefix = tmp_path / 'unit_fixture_only'
    monkeypatch.setattr(sys, 'argv', ['launcher', '--trial-root', str(trial),
        '--cache-dir', str(cache), '--out-prefix', str(prefix), '--budget-s', '1'])
    return prefix


@pytest.mark.parametrize('source', ['historical_marker_format', 'modified_exact_version'])
def test_incompatible_probe_is_rejected_before_child_launch(tmp_path, monkeypatch, source):
    content = HISTORICAL.read_bytes() if source == 'historical_marker_format' else EXACT.read_bytes()+b'# edited\n'
    prefix = arguments(tmp_path, monkeypatch, content)
    def forbidden(*args, **kwargs):
        pytest.fail('An incompatible probe reached subprocess.Popen')
    monkeypatch.setattr(launcher.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='startup probe'):
        launcher.main()
    assert not prefix.with_suffix('.log').exists()
    assert not prefix.with_suffix('.json').exists()


def test_exact_probe_marker_contract_is_recognized(tmp_path, monkeypatch):
    prefix = arguments(tmp_path, monkeypatch, EXACT.read_bytes())
    class FakeCompletedChild:
        def __init__(self, command, **kwargs):
            assert command[command.index('--device')+1] == 'cuda:0'
            stream = kwargs['stdout']
            for step in range(8):
                stream.write(f'REAL_CUDA_STEP {step} [0.0, 0.0]\n')
            stream.write('REAL_NEIGHBOR82_CUDA_WORLD_PASS '+json.dumps({'steps':8,'envs':2})+'\n')
        def wait(self, timeout):
            return 0
    monkeypatch.setattr(launcher.subprocess, 'Popen', FakeCompletedChild)
    assert launcher.main() == 0
    result = json.loads(prefix.with_suffix('.json').read_text())
    assert result['cuda_steps_observed'] == 8
    assert result['world_pass_markers'] == [{'steps':8,'envs':2}]
    assert result['source_hashes']['probe_world_startup_v396.py'] == 'f18d0de6f812aa5a7d339a75a010bc6aa68a2ec193bb178b4c6e58dc367afa6d'
