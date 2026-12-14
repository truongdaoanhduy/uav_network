"""V290: actual Zhang v_max 50m/s, not only a renamed runner/config."""
from pathlib import Path
import json
import subprocess
import pytest
import torch
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
NEW=ROOT/'research/zhang_xue/configs/scenario_v290_zhang_vmax50_h1000_h50_b20_t40.yaml'


def _world(device='cpu',envs=2):
    p=GPUWorldV80Params.from_yaml(NEW,envs=envs,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,
        emit_pooled_observation=False,
        scenario_overrides=['w_loc_team=0.0','exploration_reward_mode=ds_ignorance'])
    return WarpParallelMissionV288(p)


def test_scenario_only_changed_vmax_and_old_reproducible():
    text0=OLD.read_text();text1=NEW.read_text()
    rows0=[line for line in text0.splitlines() if not line.startswith('#') and line.strip()]
    rows1=[line for line in text1.splitlines() if not line.startswith('#') and line.strip()]
    assert len(rows0)==len(rows1)
    differences=[(a,b) for a,b in zip(rows0,rows1) if a!=b]
    assert differences==[('v_max_mps: 15.0','v_max_mps: 50.0')]
    old=GPUWorldV80Params.from_yaml(OLD,envs=1,device='cpu',seed=44)
    new=GPUWorldV80Params.from_yaml(NEW,envs=1,device='cpu',seed=44)
    assert old.v_max_mps==15.
    assert new.v_max_mps==50.
    assert old.a_max_mps2==new.a_max_mps2==5.
    assert old.dt_s==new.dt_s==1.
    assert new.horizon==1000 and new.num_buildings==20 and new.num_targets==40 and new.num_blackouts==7


def test_v290_launcher_locks_zahng_50_only():
    from scripts.gpu.run_v290_zhang_vmax50_bn import build_command
    from scripts.gpu.run_v289_zhang_actor_hidden_bn import build_command as old_build
    argv=['--algorithm','matd3','--output','/tmp/v290.json']
    a=build_command(argv)
    b=old_build(argv)
    assert a[a.index('--scenario')+1]==str(NEW)
    assert b[b.index('--scenario')+1]==str(OLD)
    assert a.count('--zhang-vmax50-v290')==1
    with pytest.raises(ValueError):build_command(argv+['--scenario',str(OLD)])
    with pytest.raises(ValueError):build_command(argv+['--zhang-vmax50-v290'])




def test_v290_learner_abi_isolated_from_v289():
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import (ZhangV290Vmax50HiddenBNMATD3,ZhangV289HiddenBNMATD3)
    assert ZhangV290Vmax50HiddenBNMATD3.checkpoint_format!=ZhangV289HiddenBNMATD3.checkpoint_format
    assert 'v290' in ZhangV290Vmax50HiddenBNMATD3.checkpoint_format


def test_cpu_end_to_end_matd3_and_heldout(tmp_path):
    from scripts.gpu.run_v290_zhang_vmax50_bn import build_command
    output=tmp_path/'v290_cpu.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu',
        '--envs','2','--steps','6','--horizon','10',
        '--batch-size','8','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2',
        '--eval-seed','55','--output',str(output)])
    out=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=155)
    assert out.returncode==0,out.stderr[-3300:]+out.stdout[-1000:]
    j=json.loads(output.read_text());assert j['status']=='V84_ROLLOUT_COMPLETED'
    assert j['world_params']['v_max_mps']==50.
    assert j['world_params']['a_max_mps2']==5.
    assert j['zhang_vmax50_v290'] and j['zhang_actor_hidden_bn_v289']
    assert j['algorithm_variant']=='v290_zhang_vmax50_hidden_bn_95d_matd3'
    assert j['actor_observation_dim']==95
    assert j['integration_pass'] and j['updates']>0
    assert j['heldout_evaluation']['completed_episodes']==2
