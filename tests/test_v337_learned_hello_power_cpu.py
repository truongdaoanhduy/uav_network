"""V337 causality tests: actual PHY packet/link and HELLO-only battery charge."""
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
import math
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67,_sum_interf_v67
from uav_network.algorithms.baselines.hello_power_matd3_v337 import (
    HelloPowerMATD3V337,HelloReplayV337,normalized_to_w)


def network(power:float,*,active:bool=True,gain:float=2.e-11,multichannel:bool=False,dt_us:int=450000):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        seed=44,routing_profile='dsdv',q_cap=8,
        source_multichannel=multichannel,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,upstream_hello_jitter=True)
    n.dims.hello_power_control=int(active)
    wp.to_torch(n.data['hello_due'])[0,1:]=10_000_000
    wp.to_torch(n.data['hello_power_setting'])[0,0]=power
    ga=np.zeros((1,3,3),np.float32)
    ga[0,0,1]=gain
    ga[0,0,2]=gain
    n.set_channel_gain(ga)
    n.step(duration_us=dt_us,max_events=9000,tx_power_w=.1,
           noise_w=4.3895770929e-13,cca_threshold_w=6.30957344e-12,
           snr_threshold=3.9810717)
    return n


@pytest.mark.parametrize('power,received,delta',[
    (.025,False,-.000135),(.10,True,0.),(.50,True,.000720),
])
def test_v337_hello_power_changes_real_dsdv_decode_and_pa_energy(power,received,delta):
    n=network(power)
    assert (int(n.data['route_hop'].numpy()[0,1,0])==0)==received
    assert int(n.data['hello_tx_airtime_us'].numpy()[0,0])==360
    assert int(n.data['tx_airtime'].numpy()[0,0])==360
    assert float(n.data['hello_extra_energy_j'].numpy()[0,0])==pytest.approx(delta,abs=2e-10)
    assert float(n.data['frame_tx_power'].numpy()[0,0])==pytest.approx(power,abs=1e-7)
    # GCS/radios which emitted no HELLO consume NO extra RF energy.
    np.testing.assert_array_equal(n.data['hello_tx_airtime_us'].numpy()[0,1:],0)


def test_v336_physics_parity_when_control_is_off_vs_100mw_control():
    baseline=network(.5,active=False)
    optin=network(.1,active=True)
    for name in ('route_hop','route_dist','route_expiry','tx_airtime',
                 'stats_control_generated_v312','event_count','now','stats_retry','stats_drop'):
        np.testing.assert_array_equal(baseline.data[name].numpy(),optin.data[name].numpy(),err_msg=name)
    assert float(baseline.data['hello_extra_energy_j'].numpy()[0,0])==0.
    assert float(optin.data['hello_extra_energy_j'].numpy()[0,0])==0.


@wp.kernel
def _probe_carrier_and_interference_v337(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(-1)
    s.frame_tx_power[e,0]=s.hello_power_setting[e,0]
    s.gain[e,0,1]=2e-11
    s.gain[e,0,2]=3e-11
    out[e,0]=float(_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,1,.1,6.30957344e-12))
    out[e,1]=_sum_interf_v67(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_lock_direct_ack,s.state,d,e,2,1,.1)


def test_v337_power_affects_cca_and_third_party_interference_not_channel_gain():
    n=network(.025,dt_us=1000)
    n.dims.hello_power_control=1
    out=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    saved_gain=n.data['gain'].numpy().copy()
    for p,busy,interf in ((.025,0.,.025*3e-11),(.5,1.,.5*3e-11)):
        wp.to_torch(n.data['hello_power_setting'])[0,0]=p
        wp.launch(_probe_carrier_and_interference_v337,dim=1,inputs=[n.state,n.dims,out],device='cpu')
        a=out.numpy()[0]
        assert a[0]==busy
        assert a[1]==pytest.approx(interf,rel=1e-6)
    # Changing TX power never silently rewrites channel gain.
    # The controlled probe assigned two deliberate gain entries only.
    new=n.data['gain'].numpy()
    assert new[0,0,1]==pytest.approx(2e-11,rel=1e-6)
    assert new[0,0,2]==pytest.approx(3e-11,rel=1e-6)
    assert saved_gain[0,1,0]==new[0,1,0]


def test_v337_power_action_and_twin_critic_learning_are_finite():
    a=HelloPowerMATD3V337(16,'cpu',seed=44)
    o=torch.randn((8,6,16))
    cont=a.act(o)
    assert cont.shape==(8,6)
    assert bool((cont.abs()<=1.).all())
    w=normalized_to_w(cont)
    assert bool(((w>=.025)&(w<=.5)).all())
    data=(o,cont,torch.randn(8),torch.randn((8,6,16)),torch.zeros(8))
    result=a.update(*data)
    assert result['updates']==1 and result['actor_loss'] is None
    result=a.update(*data)
    assert result['updates']==2 and math.isfinite(result['critic_loss']) and math.isfinite(result['actor_loss'])
    rb=HelloReplayV337(capacity=6)
    for i in range(8):rb.add(*(x[i] for x in data))
    assert len(rb.samples)==6
    assert rb.sample(4)[0].shape==(4,6,16)


def test_v337_integrated_cpu_world_and_no_contamination_of_v336():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from scripts.gpu.train_fullflow_v336 import SCENARIO,canonical_network_overrides,verify_profile_source
    from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
    kwargs=dict(envs=2,device='cpu',seed=44,**canonical_network_overrides(),
                zhang_force_action=True,zhang_reward_no_shield=True,
                strict_braking_terminate=False,emit_pooled_observation=False)
    p=GPUWorldV80Params.from_yaml(SCENARIO,**kwargs,hello_power_control_v337=True)
    w=HelloPowerWorldV337(p)
    assert w.network.dims.hello_power_control==1
    with pytest.raises(ValueError,match='finite'):
        w.step_hello_power(wp.zeros((2,6,2),dtype=wp.float32,device='cpu'),wp.zeros((2,6),dtype=wp.int32,device='cpu'),torch.full((2,6),float('nan')))
    c=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    d=wp.zeros((2,6),dtype=wp.int32,device='cpu')
    w.step_hello_power(c,d,torch.full((2,6),.5))
    energy=w.network.data['hello_extra_energy_j'].numpy()[:,:6]
    assert np.all(energy>=0) and float(energy.mean())>0
    assert w.network.data['hello_tx_airtime_us'].numpy()[:,:6].min()>=0
    assert verify_profile_source()['profile']=='V336_MATD3_DSDV_A2A_ONE_FLOW'


def test_hello_power_snapshot_does_not_change_mid_frame_and_counts_split_airtime():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        seed=44,routing_profile='dsdv',q_cap=8,
        source_multichannel=False,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True)
    n.dims.hello_power_control=1
    wp.to_torch(n.data['hello_due'])[0,1:]=10_000_000
    wp.to_torch(n.data['hello_power_setting'])[0,0]=.5
    gains=np.zeros((1,3,3),np.float32);gains[0,0,1]=2e-11
    n.set_channel_gain(gains)
    total_air=0;total_extra=0.
    for step_us in (350,100,100,100):
        n.step(duration_us=step_us,max_events=2000,tx_power_w=.1,
               noise_w=4.3895770929e-13,cca_threshold_w=6.30957344e-12,snr_threshold=3.9810717)
        if step_us==350:
            assert int(n.data['state'].numpy()[0,0])==ST_TX
            assert float(n.data['frame_tx_power'].numpy()[0,0])==pytest.approx(.5)
            wp.to_torch(n.data['hello_power_setting'])[0,0]=.025
        total_air+=int(n.data['hello_tx_airtime_us'].numpy()[0,0])
        total_extra+=float(n.data['hello_extra_energy_j'].numpy()[0,0])
    assert total_air==360
    assert total_extra==pytest.approx(.000720,abs=1e-9)
    assert int(n.data['route_hop'].numpy()[0,1,0])==0


def test_world_rejects_non_ds_dv_hello_training_and_non_90b_telemetry():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from scripts.gpu.train_fullflow_v336 import SCENARIO,canonical_network_overrides
    from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
    kwargs=dict(envs=1,device='cpu',seed=44,**canonical_network_overrides(),
        zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False,
        hello_power_control_v337=True)
    p=GPUWorldV80Params.from_yaml(SCENARIO,**kwargs,obs_schema_v2=True)
    with pytest.raises(ValueError,match='HELLO90B'):
        HelloPowerWorldV337(p)
