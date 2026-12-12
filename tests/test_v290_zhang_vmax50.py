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
        zhang_force_action=True,zhang_reward_no_shield=True,r_tp=0.0,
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


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_force_dynamics_reaches_50_caps_at_50_and_obs_normalized(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA GPU')
    w=_world(device,envs=2)
    assert w.params.v_max_mps==50.
    # 1 sec dt, 5m/s² max: speed rises 5,10,...50 and must never exceed 50.
    pos=wp.to_torch(w.buffers['positions'])
    initial=pos[:,:6,:2].clone()
    cont=torch.zeros((2,6,2),device=device,dtype=torch.float32);cont[...,0]=1.
    dest=torch.zeros((2,6),device=device,dtype=torch.int32)
    for t in range(12):
        w.step(wp.from_torch(cont),wp.from_torch(dest))
        vel=wp.to_torch(w.buffers['velocities'])[:,:6,:2]
        speed=vel.norm(dim=-1)
        assert torch.all(speed <= 50.0001)
        expected=min((t+1)*5.,50.)
        torch.testing.assert_close(speed,torch.full_like(speed,expected),atol=1e-3,rtol=0)
        obs=wp.to_torch(w.buffers['obs'])
        torch.testing.assert_close(obs[:,:6,2],vel[...,0]/50.,atol=1e-5,rtol=0)
        torch.testing.assert_close(obs[:,:6,3],vel[...,1]/50.,atol=1e-5,rtol=0)
    assert (pos[:,:6,0]-initial[...,0]).min().item()>=270.
    # Energy reservation is correctly derived from the higher maximum speed.
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
    # This legacy non-DSDV profile has no parallel ACK reserve; the current
    # FP32 preflight still includes its documented 1e-5 safety margin.
    assert w.full_step_reserve_j==pytest.approx(steady_full_step_reserve_j(50.,1.,0.1)*1.00001)
    assert w.full_step_reserve_j>1000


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
