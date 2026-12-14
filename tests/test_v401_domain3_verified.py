"""Miền3 V401: deliberate RED/GREEN contracts for Zhang/Xue sensing and blackout."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.kernels.blackout_aoi_v395 import apply_blackout_penalty_v395
from zhang_xue.gpu.state_v67 import ST_WAIT_ACK,ST_IDLE,NEVER_US,PKT_E2E_ACK
from tests.test_v399_blackout_expiry import network,setval
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280


@pytest.mark.parametrize("active,expected",[ (6,2.0),(3,1.0),(1,1.0/3.0),(0,0.0) ])
def test_d3_02_xue_eq15_normalizes_fixed_K_six(active,expected):
    device="cpu"
    norm=wp.full((1,6),1.0,dtype=wp.float32,device=device)
    battery=wp.zeros((1,6),dtype=wp.float32,device=device)
    wp.to_torch(battery)[0,:active]=100.0
    reward=wp.zeros((1,),dtype=wp.float32,device=device)
    comps=wp.zeros((1,8),dtype=wp.float32,device=device)
    blocked=wp.zeros((1,),dtype=wp.uint8,device=device)
    failed=wp.zeros((1,),dtype=wp.uint8,device=device)
    wp.launch(apply_blackout_penalty_v395,1,
       inputs=[norm,battery,reward,comps,blocked,failed,2.0],device=device)
    assert float(reward.numpy()[0])==pytest.approx(-expected,abs=1e-5)
    assert float(comps.numpy()[0,7])==pytest.approx(-expected,abs=1e-5)


def test_d3_04_blackout_does_not_reset_e2e_ack_retry_history():
    n=network()
    for key,idx,v in [
       ('state',(0,0),ST_WAIT_ACK),('deadline',(0,0),1_000_100),
       ('wait_ack_deadline',(0,0),1_000_100),('wait_ack_pid',(0,0),77),
       ('wait_ack_nh',(0,0),1),('active_slot',(0,0),0),
       ('retries',(0,0),3),('q_used',(0,0,0),1),('q_count',(0,0),1),
       ('q_type',(0,0,0),PKT_E2E_ACK),('q_expiry',(0,0,0),1_100_000),
       ('q_src',(0,0,0),0),('q_seq',(0,0,0),77),
    ]:setval(n,key,idx,v)
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    assert int(n.data['wait_ack_deadline'].numpy()[0,0])==NEVER_US
    assert int(n.data['q_count'].numpy()[0,0])==1
    assert int(n.data['active_slot'].numpy()[0,0])==0
    # Waiting for ACK means this attempt completed before blackout entry.
    assert int(n.data['retries'].numpy()[0,0])==4


def test_d3_09_dead_uav_does_not_expose_private_ds_evidence():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network.data
    b=w.buffers
    xy=b['positions'].numpy()[0,0,:2]
    cid=min(19,int(xy[1]//50))*20+min(19,int(xy[0]//50))
    pos=n['ledger_pos'].numpy().copy();pos[0,0,0,cid]=3;n['ledger_pos'].assign(pos)
    gen=n['ledger_gen'].numpy().copy();gen[0,0,0,cid]=0;n['ledger_gen'].assign(gen)
    live=local_ds_from_world_v280(w,learner_device='cpu').numpy()
    assert live[0,0,0]>.8
    bat=b['battery'].numpy().copy();bat[0,0]=0.;b['battery'].assign(bat)
    died=local_ds_from_world_v280(w,learner_device='cpu').numpy()
    assert died[0,0,:].tolist()==pytest.approx([0.,1.],abs=1e-7)
    np.testing.assert_allclose(died[0,1:],live[0,1:],rtol=0,atol=0)


def test_d3_01_strict_c3_blocks_local_cognition_until_gcs_receives():
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,
        neighbor82_v377=True,c3_gates_cognition_v401=True)
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    n=w.network.data
    wp.to_torch(n['ledger_pos'])[0,0,0,cid]=20
    wp.to_torch(n['ledger_gen'])[0,0,0,cid]=0
    apply_zhang_reward_v288(w)
    assert abs(float(w.buffers['v288_cognitive_bonus'].numpy()[0]))<1e-6
    assert abs(float(w.buffers['v288_discovery_bonus'].numpy()[0]))<1e-6
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=20
    wp.to_torch(n['ledger_gen'])[0,6,0,cid]=0
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_cognitive_bonus'].numpy()[0])==pytest.approx(30.,abs=.02)
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0])==pytest.approx(10.,abs=.02)
    assert w.params.enable_tp_unlatch is True  # V401 strict: LIVE mission success


def test_d3_01_strict_reward_guard_cannot_double_count_same_gcs_delta():
    from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393
    def f(v):return torch.tensor([v],dtype=torch.float32)
    kwargs=dict(mission=f(40.),oracle_cognitive=f(30.),oracle_discovery=f(10.),
       gcs_information_gain=f(1.),peer_information_gain=f(0.),
       radio_energy_j=f(0.),mac_retry_timeouts=f(0.),failed=f(0.),
       radio_idle_baseline_j=f(0.),discovery_is_gcs_verified=True,
       cognition_is_gcs_verified=True)
    x=compose_information_reward_v393(**kwargs,mode='gcs_c3_strict_v401')
    assert x.item()==pytest.approx(40.)
    with pytest.raises(ValueError,match='double.count|Double.count'):
        compose_information_reward_v393(**kwargs,mode='zhang_oracle_v392')


def test_d3_06_optin_true_target_live_unlatch_and_drop_counter():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,
        neighbor82_v377=True)
    w.params=replace(w.params,enable_tp_unlatch=True)
    w.params.validate()
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    n=w.network.data
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    watts=torch.full((1,6),.1,dtype=torch.float32)
    def go():w.step_radio_power(xy,dst,watts,watts,ack_power_w=watts)
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=2
    wp.to_torch(n['ledger_gen'])[0,6,0,cid]=0
    go()
    assert int(w.buffers['gcs_tp_active'].numpy()[0,cid])==1
    assert int(w.buffers['gcs_tp'].numpy()[0,cid])==1
    wp.to_torch(n['ledger_neg'])[0,6,0,cid]=3
    go()
    assert int(w.buffers['gcs_tp_active'].numpy()[0,cid])==0
    assert int(w.buffers['gcs_tp'].numpy()[0,cid])==1
    assert int(w.buffers['gcs_tp_drops'].numpy()[0])==1
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=15
    wp.to_torch(n['ledger_neg'])[0,6,0,cid]=0
    go()
    assert int(w.buffers['gcs_tp_active'].numpy()[0,cid])==1
    assert int(w.buffers['gcs_tp_drops'].numpy()[0])==1
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0])==pytest.approx(0.)


def test_d3_10_v288_target_confirmation_obeys_uncertainty_ceiling():
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    w.params=replace(w.params,ds_uncertainty_ceiling=.02,confirm_th=.95)
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    n=w.network.data
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=2  # m(F)=.96, m(U)=.04
    wp.to_torch(n['ledger_gen'])[0,6,0,cid]=0
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0])==pytest.approx(0.)
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=3  # m(F)=.992, m(U)=.008
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_discovery_bonus'].numpy()[0])==pytest.approx(10.)


def test_d3_02_xue_eq20_blackout_age_observed_only_when_opted_in():
    from scripts.gpu.network_peer_observation_v339 import network_actor85_from_world_v339
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    baseline=network_actor85_from_world_v339(w,learner_device='cpu',strict_host_checks=False)
    assert baseline.shape==(1,6,85)
    wp.to_torch(w.buffers['blackout_staleness_norm'])[0,0]=0.75
    wp.to_torch(w.buffers['blackout_staleness_norm'])[0,1]=0.9
    wp.to_torch(w.buffers['battery'])[0,1]=0.0
    observed=network_actor85_from_world_v339(w,learner_device='cpu',
       strict_host_checks=False,include_blackout_aoi_obs_v401=True)
    assert observed.shape==(1,6,86)
    assert observed[0,0,-4].item()==pytest.approx(.75)
    assert observed[0,1,-4].item()==pytest.approx(0.)
    torch.testing.assert_close(observed[...,:-4],baseline[...,:-3])
    torch.testing.assert_close(observed[...,-3:],baseline[...,-3:])


def test_d3_12_ewma_weak_positive_count_can_fade_to_exact_zero():
    from zhang_xue.gpu.kernels.sensing_v267 import _sense_visible_radius_v267
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    b,n=w.buffers,w.network.data
    p=b['positions'].numpy().copy();p[0,0,:2]=[25.,25.];b['positions'].assign(p)
    wp.to_torch(b['episode_step'])[0]=100
    wp.to_torch(n['ledger_pos'])[0,0,0,0]=1
    wp.to_torch(n['ledger_gen'])[0,0,0,0]=0
    wp.launch(_sense_visible_radius_v267,(1,6),inputs=[
        w.network.state,b['positions'],b['truth'],b['episode_step'],b['episode_id'],
        b['battery'],b['unsafe_mask'],b['failed'],w.build_wp,len(w.buildings),w.b_stride,
        44,0.,0.,0.05,0,0,50.,1],device='cpu')
    assert int(n['ledger_pos'].numpy()[0,0,0,0])==0
    assert int(n['ledger_neg'].numpy()[0,0,0,0])>=256


def test_d3_11_optin_freeze_gcs_gain_after_first_target_confirmation():
    from scripts.gpu.gcs_information_gain_v387 import gcs_information_gain_v387
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0]);b=w.buffers;n=w.network.data
    wp.to_torch(b['gcs_tp'])[0,cid]=1
    # V413 D3-07: active confirmation must accompany sticky confirmation.
    wp.to_torch(b['gcs_tp_active'])[0,cid]=1
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=2
    wp.to_torch(n['ledger_gen'])[0,6,0,cid]=0
    first=gcs_information_gain_v387(w,freeze_confirmed_targets_v401=True)
    assert first.item()>.95
    wp.to_torch(b['episode_step'])[0]+=1
    wp.to_torch(n['ledger_pos'])[0,6,0,cid]=3
    next_gain=gcs_information_gain_v387(w,freeze_confirmed_targets_v401=True)
    assert next_gain.item()==pytest.approx(0.,abs=1e-7)


def test_d3_13_no_wasted_team_belief_fusion_when_wloc_zero():
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,hello_frame_bytes=82)
    assert w.params.w_loc_team==0.
    n=w.network.data
    cid=0
    wp.to_torch(n['ledger_pos'])[0,0,0,cid]=3
    wp.to_torch(n['ledger_gen'])[0,0,0,cid]=0
    prev=float(w.buffers['team_u_prev'].numpy()[0,cid])
    assert prev==pytest.approx(1.)
    action=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    watts=torch.full((1,6),.1,dtype=torch.float32)
    w.step_radio_power(action,dst,watts,watts,ack_power_w=watts)
    assert float(w.buffers['team_u_prev'].numpy()[0,cid])==prev


from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79,_xue_discounted_count_v395
@wp.kernel
def _d3_14_ds_saturated(out:wp.array(dtype=wp.float32)):
    m=_ds_v79(100.0,0.0,wp.float64(-1.6094379124341005),wp.float64(-1.6094379124341005))
    out[0]=m[2]
    out[1]=_xue_discounted_count_v395(2.0,5.0,0.2,0.0)


def test_d3_14_saturated_ds_uncertainty_underflows_to_zero_not_artificial_floor():
    out=wp.zeros(2,dtype=wp.float32,device='cpu')
    wp.launch(_d3_14_ds_saturated,1,inputs=[out],device='cpu')
    v=out.numpy()
    assert v[0]<1e-40, '100 confirming observations should not retain arbitrary 1e-35 mass'
    assert np.isfinite(v[1]) and v[1]==0., 'standalone invalid logm must fail closed'


@pytest.mark.parametrize('already_done',[False,True])
def test_d3_02_v79_blackout_penalty_pre_done_snapshot_but_final_tick_billed(already_done):
    from zhang_xue.gpu.mission_v79 import WarpParallelMissionV79,GPUWorldV79Params
    params=GPUWorldV79Params(envs=1,device='cpu',seed=44,
        w_blackout_aoi_v395=.6,continuous_aoi_penalty_w=0.)
    w=WarpParallelMissionV79(params)
    w._update_blackout_aoi_v395=lambda blocked: None
    w.buffers['blackout_staleness_norm'].fill_(1.)
    if already_done:
        w.buffers['done'].fill_(1)
    else:
        w.params=replace(w.params,horizon=1)
    act=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    w.step(act,dst)
    if already_done:
        assert float(w.buffers['reward'].numpy()[0])==pytest.approx(0.,abs=1e-6)
    else:
        assert int(w.buffers['done'].numpy()[0])==1
        assert float(w.buffers['reward_components'].numpy()[0,7])==pytest.approx(-.6,abs=.001)


def test_d3_11_strict_xue_c3_does_not_pay_repeat_r1_after_confirmed_target():
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    w=make_one_hop_world_v365(envs=1,neighbor82_v377=True,
        hello_frame_bytes=82,c3_gates_cognition_v401=True)
    cid=int(torch.nonzero(wp.to_torch(w.buffers['truth'])[0])[0])
    net=w.network.data;b=w.buffers
    wp.to_torch(net['ledger_pos'])[0,6,0,cid]=2
    wp.to_torch(net['ledger_gen'])[0,6,0,cid]=0
    apply_zhang_reward_v288(w)
    assert float(b['v288_cognitive_bonus'].numpy()[0])>0.
    assert float(b['v288_discovery_bonus'].numpy()[0])==pytest.approx(10.)
    # V407: sticky ever-TP alone cannot freeze cognition, because live TP
    # can unlatch after a false negative. This scenario keeps LIVE TP true.
    wp.to_torch(b['gcs_tp'])[0,cid]=1
    wp.to_torch(b['gcs_tp_active'])[0,cid]=1
    wp.to_torch(net['ledger_pos'])[0,6,0,cid]=3
    apply_zhang_reward_v288(w)
    assert float(b['v288_cognitive_bonus'].numpy()[0])==pytest.approx(0.,abs=1e-7)
    assert float(b['v288_discovery_bonus'].numpy()[0])==pytest.approx(0.,abs=1e-7)


def test_d3_04_blackout_ack_wait_stale_slot_cleans_retry_ownership():
    n=network()
    for key,idx,val in [('state',(0,0),ST_WAIT_ACK),
        ('wait_ack_deadline',(0,0),1_000_100),
        ('active_slot',(0,0),0),('retries',(0,0),4),
        ('q_used',(0,0,0),0),('q_count',(0,0),0)]:
        setval(n,key,idx,val)
    n.step(duration_us=10000,max_events=10000)
    assert int(n.data['overflow'].numpy()[0])==0
    assert int(n.data['active_slot'].numpy()[0,0])==-1
    assert int(n.data['retries'].numpy()[0,0])==0
    assert int(n.data['wait_ack_deadline'].numpy()[0,0])==NEVER_US
