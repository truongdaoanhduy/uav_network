import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from scripts.gpu.compact_actor_obs_v404 import network_actor80_compact_v404
from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.environment.core import ZhangXue7NodePacketEnv


def test_first_masked_observation_has_unknown_and_absent_peer_padding():
    w=make_one_hop_world_v365(envs=2,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)
    mask=wp.array(np.array([1,0],np.uint8),dtype=wp.uint8,device='cpu')
    local=local_ds_from_world_v280(w,learner_device='cpu',only_mask_u8=mask)
    torch.testing.assert_close(local[1,:,0],torch.zeros(6))
    torch.testing.assert_close(local[1,:,1],torch.ones(6))
    obs=network_actor80_compact_v404(w,only_mask_u8=mask)
    peers=obs[1,:,47:77].reshape(6,5,6)
    torch.testing.assert_close(peers[...,:5],torch.zeros(6,5,5))
    torch.testing.assert_close(peers[...,5],torch.ones(6,5))


@pytest.mark.parametrize('rectangle,start,end,expected',[
    (True,(0.,150.),(5e-9,250.),1),
    (True,(0.,150.),(-5e-9,250.),0),
    (True,(0.,150.),(0.,250.),0),
    (False,(480.,500.),(530.,500.),1),
    (False,(480.,500.),(470.,500.),0),
    (False,(480.,500.),(480.,550.),0)])
def test_boundary_sweeps_charge_only_an_interior_cut(rectangle,start,end,expected):
    prev=np.zeros((1,6,2),np.float32);prev[0,0]=start
    pos=np.zeros((1,6,3),np.float32);pos[0,0,:2]=end
    battery=np.array([[1000.,0,0,0,0,0]],np.float32)
    building=np.array([[50.,150.,50.,-50.]] if rectangle else [[500.,500.,20.,110.]],np.float32)
    reward=wp.zeros(1,dtype=wp.float32,device='cpu');counts=wp.zeros((1,3),dtype=wp.int32,device='cpu')
    wp.launch(_extra_swept_penalty_v306,1,[wp.array(pos,device='cpu'),wp.array(prev,device='cpu'),
        wp.array(battery,device='cpu'),wp.array(building,device='cpu'),1,0,50.,reward,
        wp.zeros((1,8),dtype=wp.float32,device='cpu'),wp.zeros(1,dtype=wp.uint8,device='cpu'),
        counts,wp.zeros(1,dtype=wp.uint8,device='cpu'),30.],device='cpu')
    assert counts.numpy()[0,0]==expected
    assert reward.numpy()[0]==-30.*expected


@pytest.mark.parametrize('option',['enable_accel_energy','enable_tx_power_control'])
def test_cpu_preflight_supports_conservative_acceleration_and_power_reserves(option):
    cfg=EnvConfigV54(energy_full_step_preflight=True,**{option:True})
    env=ZhangXue7NodePacketEnv(cfg,seed=44);env.reset(seed=44)
    env.battery_j.fill(.001)
    kwargs={'tx_power_w':np.full(6,.1)} if option=='enable_tx_power_control' else {}
    env.step(np.zeros((6,2)),np.zeros(6,dtype=np.int64),**kwargs)
    assert not (env.battery_j>0).any()


@pytest.mark.parametrize('unlatch',[False,True])
def test_cpu_tp_unlatch_switch_controls_live_latch(unlatch):
    env=ZhangXue7NodePacketEnv(EnvConfigV54(enable_tp_unlatch=unlatch,
        static_evidence_mode='raw_u16_count',ds_aoi_eta=0.),seed=44)
    env.reset(seed=44);cid=int(np.flatnonzero(env.true_targets)[0])
    env.gcs_tp_latch[cid]=1;env.gcs_tp_active[cid]=1
    env.net.ledger_gen_ts_s[6,0,cid]=0;env.net.ledger_pos[6,0,cid]=1;env.net.ledger_neg[6,0,cid]=2
    env.step(np.zeros((6,2)),np.zeros(6,dtype=np.int64))
    assert env.gcs_tp_active[cid]==(0 if unlatch else 1)
    assert env.gcs_tp_belief_drops==(1 if unlatch else 0)


def test_no_sensing_after_motion_depletes_battery():
    from dataclasses import replace
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)
    w.params=replace(w.params,energy_full_step_preflight=False,pd=1.,pf=1.)
    w.buffers['battery'].fill_(1.)
    before=w.network.data['ledger_gen'].numpy().copy()
    w.step(wp.zeros((1,6,2),dtype=wp.float32,device='cpu'),
           wp.zeros((1,6),dtype=wp.int32,device='cpu'))
    assert (w.buffers['battery'].numpy()==0).all()
    assert (w.buffers['battery_pre_motion_v384'].numpy()>0).any()
    np.testing.assert_array_equal(w.network.data['ledger_gen'].numpy(),before)


def test_depleted_uav_blackout_age_uses_current_battery():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)
    w.buffers['battery_pre_motion_v384'].fill_(100.)
    w.buffers['battery'].zero_()
    pos=w.buffers['positions'].numpy().copy()
    pos[0,:,:2]=(w.blackout_wp.numpy()[0,:2].astype(float)+.5)*50.
    w.buffers['positions'].assign(pos)
    w.buffers['blackout_aoi_steps'].fill_(9)
    w.buffers['blackout_staleness_norm'].fill_(.5)
    w._update_blackout_aoi_v395(w.buffers['post_step_blocked'])
    assert (w.buffers['blackout_aoi_steps'].numpy()==0).all()
    assert (w.buffers['blackout_staleness_norm'].numpy()==0).all()


def test_reward_cache_has_no_unused_live_tp_snapshot():
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)
    assert 'gcs_ds_cache_v407' in w.buffers
    assert 'gcs_tp_active_pre_reward_v407' not in w.buffers
