"""V282 runner must train discrete MAC actions, not silently use heuristics."""
import json
import subprocess
import sys
from pathlib import Path
import pytest
from scripts.gpu.run_v282_zhang_root_learned_comm import build_command

ROOT=Path(__file__).resolve().parents[1]


def test_wrapper_protects_zhang_root_scenario_with_opt_in_learned_peer():
    cmd=build_command(['--algorithm','matd3','--world-device','cpu',
                       '--learner-device','cpu','--output','/tmp/a.json'])
    assert '--learned-communication' in cmd
    assert cmd[cmd.index('--actor-observation-mode')+1]=='zhang_local55'
    assert cmd.count('--scenario-set')==2
    assert 'enable_peer_dissemination=true' in cmd
    assert 'enable_data_mule_forwarding=true' in cmd
    for wrong in ('--scenario','--actor-observation-mode','--learned-communication','--baseline-mode','--resume'):
        with pytest.raises(ValueError):build_command([wrong,'bad'])


def test_runner_learns_communication_and_fits_original_1000_step_scenario_cpu(tmp_path):
    out=tmp_path/'learned.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
                       '--world-device','cpu','--learner-device','cpu',
                       '--envs','4','--steps','8','--batch-size','16',
                       '--learning-starts','16','--replay-capacity','128',
                       '--updates-per-step','2','--seed','44','--output',str(out)])
    res=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=70)
    assert res.returncode==0,res.stderr[-1500:]+res.stdout[-1500:]
    d=json.loads(out.read_text())
    assert d['status']=='V84_ROLLOUT_COMPLETED'
    assert d['actor_observation_dim']==55
    assert d['comm_policy']=='learned_masked_3class'
    assert d['baseline_mode']=='zhang55_hybrid_learned_comm'
    assert d['actor_architecture']=='independent_relu256x256_xy2_comm3'
    assert d['underlying_config_mode']=='canonical_continuous'
    assert d['world_params']['emit_pooled_observation'] is False
    assert d['world_params']['enable_peer'] is True
    assert sum(d['learned_comm_action_counts'].values())==4*8*6
    assert d['learned_comm_action_counts']['SILENT']>0
    assert d['learned_comm_legal_counts']['SILENT']==4*8*6
    assert d['learned_comm_legal_counts']['GCS']>=d['learned_comm_action_counts']['GCS']
    assert d['learned_comm_legal_counts']['PEER']>=d['learned_comm_action_counts']['PEER']
    assert d['updates']>0
    assert d['integration_pass'] and d['safety_gate_pass']
    # No change to target threshold, Pd/Pf and network physical constants
    assert d['world_params']['pd']==0.9 and d['world_params']['pf']==0.1
