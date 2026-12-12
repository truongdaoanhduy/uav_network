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

def test_train_and_eval_both_propagate_a2a_backend_and_reject_source_drift():
    train = (Path(__file__).resolve().parents[1] /
             'scripts/gpu/run_v81_real_rollout.py').read_text()
    ev = (Path(__file__).resolve().parents[1] /
          'scripts/gpu/episode_metrics_v87.py').read_text()
    assert train.count('uavnetsim_warp_a2a_v298=bool(args.uavnetsim_warp_a2a_v298)') == 2
    assert 'effective PHY/MAC is not UavNetSim' in train
    assert 'V298 held-out evaluation requires verified' in ev
    assert 'params.cw_inclusive_upper != 0' in ev
