"""V284 Zhang-style reward: no shield; collisions incur loss, not termination."""
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80

SCENARIO=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


def setup_world(device):
    wp.init()
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=3,device=device,seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False)
    w=WarpParallelMissionV80(p)
    pos=wp.to_torch(w.buffers['positions']); vel=wp.to_torch(w.buffers['velocities'])
    b=wp.to_torch(w.build_wp)
    b[:,0:2]=-500.  # isolate geometry; move one specific building back after placement
    coords=torch.tensor([[60.,60.],[250.,60.],[450.,60.],[650.,60.],[850.,60.],[250.,850.]],device=device)
    pos[:,:6,:2]=coords
    vel[:,:,:]=0.
    return w,pos,b


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_all_three_zhang_penalties_no_shield_or_collision_termination(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w,pos,b=setup_world(device)
    # Case 0: 2 colliding UAVs -> each -30, total -60 in team reward
    pos[0,1,:2]=pos[0,0,:2]
    # Case 1: one UAV inside known building; use exact footprint center
    b[1*20+0,0:4]=torch.tensor([60.,60.,60.,-60.],device=device)
    # Case 2: one UAV outside AoI; other vehicles remain inside
    pos[2,0,0]=1001.
    zero=wp.zeros((3,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((3,6),dtype=wp.int32,device=device)
    w.step(zero,dest)
    penalties=wp.to_torch(w.buffers['reward_components'])[:,4].cpu()
    counts=wp.to_torch(w.buffers['zhang_violations']).cpu()
    assert penalties.tolist()==pytest.approx([-60.,-30.,-20.],abs=1e-3)
    assert counts.tolist()==[[0,2,0],[1,0,0],[0,0,1]]  # entry,collision,outside
    assert not wp.to_torch(w.buffers['terminated']).any()
    assert not wp.to_torch(w.buffers['failed']).any()
    assert float(wp.to_torch(w.buffers['intervention']).abs().sum())==0.
    assert torch.equal(wp.to_torch(w.buffers['obs'])[...,14:514],torch.zeros((3,6,500),device=device))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_no_shield_executes_force_exactly_even_at_collision(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    w,pos,b=setup_world(device)
    pos[0,1,:2]=pos[0,0,:2]
    a=torch.zeros((3,6,2),device=device)
    a[:,:,0]=1.
    a[:,:,1]=0.
    before=pos.clone()
    w.step(wp.from_torch(a),wp.zeros((3,6),dtype=wp.int32,device=device))
    v=wp.to_torch(w.buffers['velocities'])
    expected=before[:,:6,:2]+torch.tensor([5.,0.],device=device)
    torch.testing.assert_close(v[:,:6,:],torch.tensor([5.,0.],device=device).expand(3,6,2),atol=1e-4,rtol=0)
    torch.testing.assert_close(pos[:,:6,:2],expected,atol=1e-4,rtol=0)
    assert int(wp.to_torch(w.buffers['zhang_violations'])[0,1])==2
    assert not bool(wp.to_torch(w.buffers['failed']).any())


def test_optin_requires_zhang_force_and_isolated_from_legacy():
    with pytest.raises(ValueError,match='force'):
        WarpParallelMissionV80(GPUWorldV80Params.from_yaml(SCENARIO,envs=1,device='cpu',zhang_reward_no_shield=True))
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=1,device='cpu',zhang_force_action=True)
    w=WarpParallelMissionV80(p)
    assert not p.zhang_reward_no_shield
    assert 'zhang_violations' not in w.buffers


def test_zhang_local_ds_does_not_fake_edge_cell_evidence_when_outside_aoi():
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    w,pos,b=setup_world('cpu')
    # A UAV at x=1001 should have no native DS cell, even when the
    # 20x20 border cell contains positive evidence from this UAV.
    cid=19+20*int(float(pos[0,0,1])/50)
    l=wp.to_torch(w.network.state.ledger_pos)
    g=wp.to_torch(w.network.state.ledger_gen)
    l[0,0,0,cid]=2
    g[0,0,0,cid]=0
    pos[0,0,0]=1001.
    actual=local_ds_from_world_v280(w,learner_device='cpu')[0,0].tolist()
    assert actual==pytest.approx([0.,1.],abs=1e-6)

def test_no_shield_kernel_dispatch_and_reward_component_conservation():
    wp.init()
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=2,device='cpu',seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False)
    class World(WarpParallelMissionV80):
        def _launch(self,kernel,dim,inputs):
            self.kernel_names.append(kernel.__name__)
            return super()._launch(kernel,dim,inputs)
        def __init__(self,params):
            self.kernel_names=[]
            super().__init__(params)
    w=World(p)
    world_action=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    world_dest=wp.zeros((2,6),dtype=wp.int32,device='cpu')
    w.step(world_action,world_dest)
    assert '_move_v80_open' not in w.kernel_names
    assert '_move_nominal_force_v284' in w.kernel_names
    assert '_zhang_penalty_v284' in w.kernel_names
    assert '_observe_map_v79' not in w.kernel_names
    r=wp.to_torch(w.buffers['reward'])
    components=wp.to_torch(w.buffers['reward_components'])
    torch.testing.assert_close(components.sum(-1),r,rtol=5e-5,atol=2e-4)
