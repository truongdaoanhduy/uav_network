"""V298 launcher opt-in non-regression and explicit provenance."""
import shlex
from pathlib import Path
import pytest
from scripts.gpu.run_v298_uavnetsim_warp_matd3 import SCENARIO, build_command
from scripts.gpu.run_v295_matd3_reference import build_command as build_v295

def test_v298_optin_uses_provenance_and_unchanged_actor():
    cmd = build_command(['--algorithm','matd3','--output','/tmp/v298.json'])
    joined=shlex.join(cmd)
    assert cmd.count('--uavnetsim-warp-a2a-v298')==1
    assert cmd.count('--matd3-reference-v295')==1
    assert '--learned-communication' not in cmd
    assert '--zhang-actor-hidden-bn-v289' not in cmd
    assert cmd[cmd.index('--scenario')+1] == str(SCENARIO)
    assert '--actor-observation-mode zhang_eq26_footprint95' in joined
    assert '--baseline-mode canonical_continuous' in joined

def test_v295_original_remains_on_original_yaml():
    old = build_v295(['--algorithm','matd3','--output','/tmp/v295.json'])
    assert '--uavnetsim-warp-a2a-v298' not in old
    assert Path(old[old.index('--scenario')+1]).name == 'scenario_v293_t15_b10_no_network3.yaml'

def test_v298_rejects_backend_flag_injection():
    with pytest.raises(ValueError, match='flag is set'):
        build_command(['--uavnetsim-warp-a2a-v298'])
