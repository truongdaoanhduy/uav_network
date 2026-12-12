"""G08: actual joint-radio V345 policy world must include Zhang Eq27/28.

The configured V345 world has w_loc_team=0, so legacy _reward_v79 alone
cannot supply the required local DS cognitive delta. The separate V288
class has a reference implementation; this is a regression at the factory
and step_radio_power entrypoint actually used by training.
"""
import torch
import pytest
import warp as wp
from dataclasses import replace
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345 as _create_radio_world

def make_radio_energy_world_v345(**kwargs):
    # Historical Zhang 2024 local-belief experiment, explicitly NOT Xue C3.
    world=_create_radio_world(**kwargs)
    world.params=replace(world.params,enforce_xue_blackout_c3_v395=False,
        zhang_require_truth_v395=False,zhang_once_per_cell_v387=False)
    return world


def test_joint_radio_step_uses_local_ds_information_gain_not_only_gcs_bonus():
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    assert world.params.zhang_reward_no_shield
    assert world.params.exploration_reward_mode=='ds_ignorance'
    assert world.params.w_loc_team==0.0
    assert world.params.pd==.9 and world.params.pf==.1
    assert world.params.fov_radius_m==100.0
    assert world.params.uav_alt_m==100.0
    a=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    d=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1,dtype=torch.float32)
    before=int((world.network.data['ledger_gen'].numpy()[:,:6]>=0).sum())
    assert before==0
    world.step_radio_power(a,d,power,power)
    after=int((world.network.data['ledger_gen'].numpy()[:,:6]>=0).sum())
    assert after>0
    components=wp.to_torch(world.buffers['reward_components']).clone()
    # Zhang Eq.(27) must reward reduced ignorance despite no GCS DATA yet.
    assert float(components[0,0])>0.0, 'Missing Zhang Eq27 cognitive reward from V345 production step'
    assert 'v288_cognitive_bonus' in world.buffers
    assert float(wp.to_torch(world.buffers['v288_cognitive_bonus'])[0])>0.0
    # First tick did not inject any GCS DATA (all UAV SILENT).
    assert int(world.network.data['stats_gcs'].numpy()[0])==0


def test_direct_step_and_radio_power_step_reward_identical_no_double_counting():
    # V339 inherited step_hello_power uses super().step and bypasses the V345
    # direct-step override. Both entrypoints must do Eq27 exactly once.
    direct=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    radio=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    powers=torch.full((1,6),.1)
    direct.step(xy,dest)
    radio.step_radio_power(xy,dest,powers,powers)
    for name in ('v288_cognitive_bonus','v288_discovery_bonus','reward','reward_components','v288_prev_ignorance','v288_was_above'):
        torch.testing.assert_close(wp.to_torch(direct.buffers[name]),wp.to_torch(radio.buffers[name]),rtol=2e-5,atol=2e-5)
    for w in (direct,radio):
        cognitive=float(wp.to_torch(w.buffers['v288_cognitive_bonus'])[0])
        assert cognitive>0
        comp=wp.to_torch(w.buffers['reward_components'])[0]
        assert float(comp[0])==pytest.approx(cognitive,abs=1e-4)
        assert float(comp.sum())==pytest.approx(float(wp.to_torch(w.buffers['reward'])[0]),abs=1e-3)


def test_eq28_remote_cell_crosses_95_percent_once_without_gcs_or_truth_oracle():
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    # Cell 399 is far outside all UAVs' launch FoVs and cannot be directly
    # sensed in the first 2 steps; reward is based on a known DS mass only.
    cid=399
    wp.to_torch(w.network.data['ledger_pos'])[0,0,0,cid]=2
    wp.to_torch(w.network.data['ledger_neg'])[0,0,0,cid]=0
    wp.to_torch(w.network.data['ledger_gen'])[0,0,0,cid]=0
    # A + B = two genuine positive observations under DS mf=0.8, me=0.8.
    # m(F)=1-0.2**2=0.96>=0.95.
    wp.to_torch(w.buffers['truth']).zero_()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    power=torch.full((1,6),.1)
    w.step_radio_power(xy,dest,power,power)
    assert int(wp.to_torch(w.buffers['v288_was_above'])[0,cid])==1
    assert int(wp.to_torch(w.buffers['v288_crossed'])[0,cid])==1
    assert float(wp.to_torch(w.buffers['v288_discovery_bonus'])[0])>=10.0
    assert int(w.network.data['stats_gcs'].numpy()[0])==0
    w.step_radio_power(xy,dest,power,power)
    assert int(wp.to_torch(w.buffers['v288_was_above'])[0,cid])==1
    assert int(wp.to_torch(w.buffers['v288_crossed'])[0,cid])==0


def test_selective_reset_clears_only_selected_world_eq27_history():
    import numpy as np
    w=make_radio_energy_world_v345(envs=2,seed=44,enabled=False)
    xy=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((2,6),dtype=wp.int32,device='cpu')
    power=torch.full((2,6),.1)
    w.step_radio_power(xy,dest,power,power)
    state=wp.to_torch(w.buffers['v288_prev_ignorance'])
    assert bool((state[0]<1).any()) and bool((state[1]<1).any())
    env1_before=state[1].clone()
    w.reset(np.array([1,0],dtype=np.uint8))
    torch.testing.assert_close(state[0],torch.ones_like(state[0]),rtol=0,atol=0)
    torch.testing.assert_close(state[1],env1_before,rtol=0,atol=0)
    assert int(wp.to_torch(w.buffers['episode_step'])[0])==0
    assert int(wp.to_torch(w.buffers['episode_step'])[1])==1
    assert float(wp.to_torch(w.buffers['v288_cognitive_bonus'])[0])==0.0
    w.step_radio_power(xy,dest,power,power)
    assert float(wp.to_torch(w.buffers['v288_cognitive_bonus'])[0])>0.0


def test_sensor_100m_footprint_cell_centers_exact_independent_oracle():
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    assert w.params.fov_radius_m==100.0
    pos=wp.to_torch(w.buffers['positions'])
    pos[0,0,0:2]=torch.tensor([500.,500.])
    wp.to_torch(w.buffers['pos_xy'])[0,0,:]=torch.tensor([500.,500.])
    wp.to_torch(w.buffers['velocities']).zero_()
    # Move all building footprints away to isolate the circle geometry.
    wp.to_torch(w.build_wp)[:,0:2]=-900.0
    w.step_radio_power(wp.zeros((1,6,2),dtype=wp.float32,device='cpu'),
                       wp.zeros((1,6),dtype=wp.int32,device='cpu'),
                       torch.full((1,6),.1),torch.full((1,6),.1))
    observed={int(k) for k in (wp.to_torch(w.network.data['ledger_gen'])[0,0,0,:]>=0).nonzero().flatten().tolist()}
    expected={iy*20+ix for iy in range(20) for ix in range(20)
       if ((ix+.5)*50-500.)**2+((iy+.5)*50-500.)**2<=100.**2}
    assert observed==expected
    assert not bool(wp.to_torch(w.buffers['failed']).any())
