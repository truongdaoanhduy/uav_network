"""V283 separate paper-force launcher and heldout dynamics are not silently mixed."""
import json
import subprocess
from pathlib import Path
import pytest
from scripts.gpu.run_v283_zhang_force_learned_comm import build_command
ROOT=Path(__file__).resolve().parents[1]

def test_v283_launcher_enforces_force_and_v282_can_not_claim_force():
    command=build_command(['--algorithm','matd3','--output','/tmp/v283.json'])
    assert command.count('--zhang-force-action')==1
    assert '--learned-communication' in command
    assert 'zhang_local55' in command
    from scripts.gpu.run_v282_zhang_root_learned_comm import build_command as legacy
    with pytest.raises(ValueError):legacy(['--algorithm','matd3','--zhang-force-action','--output','/tmp/legacy.json'])
    with pytest.raises(ValueError):build_command(['--algorithm','masac','--output','/tmp/bad.json'])
    with pytest.raises(ValueError):build_command(['--algorithm','matd3','--zhang-force-action','--output','/tmp/bad.json'])


def test_v283_cpu_integrated_force_motion_and_heldout(tmp_path):
    out=tmp_path/'force.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','3','--steps','6',
        '--batch-size','6','--learning-starts','6','--replay-capacity','64',
        '--updates-per-step','2','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(out)])
    result=subprocess.run(cmd,text=True,capture_output=True,cwd=ROOT,timeout=110)
    assert result.returncode==0,result.stderr[-1500:]+result.stdout[-500:]
    data=json.loads(out.read_text())
    assert data['status']=='V84_ROLLOUT_COMPLETED'
    assert data['action_semantics']=='zhang_2024_force_xy_eq1_m1_bounded_Fmax_m_a_max'
    assert data['world_params']['zhang_force_action'] is True
    assert data['world_params']['emit_pooled_observation'] is False
    assert data['comm_policy']=='learned_masked_3class'
    assert data['baseline_mode']=='zhang55_force_hybrid_learned_comm'
    assert data['heldout_evaluation']['completed_episodes']==2
    assert data['heldout_evaluation']['world_params_zhang_force_action'] is True
    assert data['updates']>0 and data['integration_pass'] and data['safety_gate_pass']
