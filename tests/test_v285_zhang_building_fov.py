"""V285: local, FOV-limited Zhang Eq.(26) building observations (no map oracle)."""
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277, encode_actor_observation_v277

SCENARIO = Path(__file__).resolve().parents[1] / 'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def test_v285_actor_contract_and_network_mask_tail():
    raw = torch.zeros(2, 6, 549)
    raw[..., 4] = 1
    mask = torch.tensor([1., 0., 1.]).expand(2, 6, 3).clone()
    ds = torch.tensor([0.3, 0.5]).expand(2, 6, 2).clone()
    buildings = torch.tensor([1., 1., 0., 0., 0.]).repeat(2, 6, 20)
    buildings[..., 0:5] = torch.tensor([0.06, 0.02, 0.04, 0.05, 1.0])
    got = encode_actor_observation_v277(raw, mask, 'zhang_local55_building_fov', local_ds=ds, building_fov=buildings)
    old = encode_actor_observation_v277(raw, mask, 'zhang_local55', local_ds=ds)
    assert actor_observation_dim_v277(549, 'zhang_local55_building_fov', 3) == 155
    assert got.shape == (2, 6, 155)
    torch.testing.assert_close(got[..., :52], old[..., :52])
    torch.testing.assert_close(got[..., 52:152], buildings)
    torch.testing.assert_close(got[..., -3:], mask)
    np.testing.assert_array_equal(got.numpy(), encode_actor_observation_v277(raw.numpy(), mask.numpy(), 'zhang_local55_building_fov', local_ds=ds.numpy(), building_fov=buildings.numpy()))
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw, mask, 'zhang_local55_building_fov', local_ds=ds)
    invalid=buildings.clone()
    invalid[...,5:10]=torch.tensor([0.,0.,0.1,0.1,0.]) # invisible building must be sentinel
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw, mask, 'zhang_local55_building_fov', local_ds=ds, building_fov=invalid)




def test_v285_launcher_preserves_v284_and_selects_fov_observation():
    from scripts.gpu.run_v285_zhang_building_fov import build_command
    cmd=build_command(['--algorithm','matd3','--output','/tmp/v285_fov_test.json'])
    assert '--zhang-reward-no-shield' in cmd and '--zhang-force-action' in cmd
    assert cmd.count('--actor-observation-mode') == 1
    assert cmd[cmd.index('--actor-observation-mode')+1]=='zhang_local55_building_fov'
    assert '--learned-communication' in cmd


def test_v285_cpu_train_and_heldout_end_to_end(tmp_path):
    """The same 155D sensor feeds actions during training and held-out eval."""
    import json, subprocess, sys
    from scripts.gpu.run_v285_zhang_building_fov import build_command
    root=Path(__file__).resolve().parents[1]
    output=tmp_path/'v285_cpu.json'
    cmd=build_command([
        '--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','5',
        '--horizon','10','--batch-size','4','--learning-starts','4',
        '--replay-capacity','32','--updates-per-step','1',
        '--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(output),
    ])
    result=subprocess.run(cmd,cwd=root,capture_output=True,text=True,timeout=130)
    assert result.returncode==0, result.stderr[-1500:]+'\n'+result.stdout[-500:]
    d=json.loads(output.read_text())
    assert d['status']=='V84_ROLLOUT_COMPLETED'
    assert d['world_steps']==5 and d['updates']>0
    assert d['actor_observation_mode']=='zhang_local55_building_fov'
    assert d['actor_observation_dim']==155
    assert d['local_building_fov'] is True
    assert d['world_params']['zhang_reward_no_shield'] is True
    assert d['world_params']['zhang_force_action'] is True
    assert d['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'
    assert d['heldout_evaluation']['completed_episodes']==2
    assert d['integration_pass'] and d['learning_updates_executed']


def test_v285_no_cross_world_building_leak_or_boundary_lookahead():
    from zhang_xue.gpu.zhang_building_fov_v285 import building_fov_from_world_v285
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=2,device='cpu',seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False)
    w=WarpParallelMissionV80(p)
    pos=wp.to_torch(w.buffers['positions'])
    b=wp.to_torch(w.build_wp)
    b[:,0:2]=-1000.
    # Same UAV position in two different environments, but a building in env 0 only.
    pos[:,0,:2]=torch.tensor([110.,200.])
    b[0,:4]=torch.tensor([200.,200.,40.,-50.]) # at exact FOV edge, 50 m
    first=building_fov_from_world_v285(w,learner_device='cpu')
    assert first[0,0,4]==1.
    assert first[1,0,4]==0.
    pos[0,0,0]=109. # 51 m from footprint, outside FOV
    last=building_fov_from_world_v285(w,learner_device='cpu')
    assert last[0,0,:5].tolist()==[1.,1.,0.,0.,0.]
    assert last[1,0,:5].tolist()==[1.,1.,0.,0.,0.]
