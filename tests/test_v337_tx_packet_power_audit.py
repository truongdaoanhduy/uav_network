"""V337 audit: real transmitted DATA/ACK remain 100mW under HELLO Tx learning.

These tests complement the HELLO decode tests. Original V337 pilot sent SILENT
application traffic, so observing DATA/ACK was previously NOT exercised.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1

import numpy as np
import pytest
import torch
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NEVER_US,ST_TX,ST_TX_ACK,NetworkBuffersV67,SimDimsV67,
)
from zhang_xue.gpu.kernels.mac_v67 import (
    _source_overlap_energy_v319,_source_frame_sinr_v319,
)


def _copy_cell(net,name,ix,value):
    arr=net.data[name].numpy()
    arr[ix]=value
    wp.copy(net.data[name],wp.array(arr,dtype=net.data[name].dtype,device=net.device))


def _network_for_data():
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=1,grid_w=2,q_cap=16,device='cpu',
        routing_profile='dsdv',cw_inclusive_upper=0,
        enable_strongest_capture=True,upstream_hello_jitter=True,
        overlap_weighted_sinr_optin=True,decouple_wait_ack=True,
    )
    net.dims.hello_power_control=1
    _copy_cell(net,'hello_power_setting',(0,0),.50)
    _copy_cell(net,'hello_power_setting',(0,1),.10)
    for node in range(2):
        _copy_cell(net,'hello_due',(0,node),NEVER_US)
        _copy_cell(net,'dsdv_purge_due',(0,node),NEVER_US)
    _copy_cell(net,'route_hop',(0,0,1),1)
    _copy_cell(net,'route_dist',(0,0,1),1)
    _copy_cell(net,'route_expiry',(0,0,1),NEVER_US)
    net.set_channel_gain(np.array([[[0.,1.e-9],[1.e-9,0.]]],np.float32))
    # One actual 20B DATA packet, enqueued in the real Warp MAC FIFO.
    # Keep this test independent of the upstream SimPy timeline test module.
    from zhang_xue.gpu.state_v67 import PKT_DATA
    for name,index,value in (
        ('q_count',(0,0),1),('q_used',(0,0,0),1),
        ('q_order',(0,0,0),0),('q_type',(0,0,0),PKT_DATA),
        ('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
        ('q_entries',(0,0,0),1),('q_expiry',(0,0,0),NEVER_US),
        ('q_pid',(0,0,0),1),('q_seq',(0,0,0),1),
        ('q_visited',(0,0,0),1),('q_hops',(0,0,0),0),
    ):
        _copy_cell(net,name,index,value)
    return net


def test_real_data_and_source_direct_ack_power_remain_100mw_when_hello_setting_is_500mw():
    net=_network_for_data()
    data_power=[]
    mac_ack_power=[]
    direct_ack_seen=False
    total_air_us=np.zeros(2,dtype=np.int64)
    total_hello_air_us=0
    total_hello_delta_j=0.0
    for _ in range(90):
        net.step(duration_us=40,max_events=10000)
        state=net.data['state'].numpy()[0]
        p=net.data['frame_tx_power'].numpy()[0]
        nh=net.data['next_hop'].numpy()[0]
        if int(state[0])==ST_TX and int(nh[0])==1:
            data_power.append(float(p[0]))
        if int(state[1])==ST_TX_ACK:
            mac_ack_power.append(float(p[1]))
        now=int(net.data['now'].numpy()[0]); ends=net.data['direct_ack_end'].numpy()[0]
        direct_ack_seen |= bool(np.any((ends>now)&(ends<NEVER_US)))
        total_air_us += net.data['tx_airtime'].numpy()[0]
        total_hello_air_us+=int(net.data['hello_tx_airtime_us'].numpy()[0].sum())
        total_hello_delta_j+=float(net.data['hello_extra_energy_j'].numpy()[0].sum())
    assert data_power and all(p==pytest.approx(.1,abs=1e-7) for p in data_power)
    assert direct_ack_seen
    assert all(p==pytest.approx(.1,abs=1e-7) for p in mac_ack_power)
    assert int(net.data['source_direct_ack_phy_ok'].numpy()[0])==1
    assert int(net.data['stats_gcs'].numpy()[0])==1
    assert list(total_air_us)==[312,120]  # actual 312us DATA + 120us source ACK
    assert total_hello_air_us==0
    assert total_hello_delta_j==0.0  # changing HELLO setting cannot charge DATA
    assert int(net.data['overflow'].numpy()[0])==0


@wp.kernel
def _mixed_data_hello_interference(
    s:NetworkBuffersV67,d:SimDimsV67,
    out:wp.array2d(dtype=wp.float32),
):
    e=wp.tid()
    # Data source 0 -> GCS(2), simultaneous HELLO by UAV1.
    s.now[e]=0
    s.rx_interf_last_us[e,0]=0
    s.state[e,0]=wp.int8(ST_TX)
    s.state[e,1]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(2)
    s.next_hop[e,1]=wp.int8(-1)
    s.frame_tx_power[e,0]=0.1
    s.frame_tx_power[e,1]=s.hello_power_setting[e,1]
    s.gain[e,0,2]=8.e-11
    s.gain[e,1,2]=5.e-11
    s.dsdv_purge_due[e,0+2*d.n_radio]=1
    s.dsdv_purge_due[e,1+2*d.n_radio]=1
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,100,0.1)
    idx=d.n_radio+2*0*d.n_radio+2
    out[e,0]=s.rx_interf_energy[e,idx]
    out[e,1]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,2,0,100,4.3895770929e-13,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,2]=s.frame_tx_power[e,0]
    out[e,3]=s.frame_tx_power[e,1]


@pytest.mark.parametrize('hello_power',(.025,.10,.50))
def test_real_source_overlap_data_desired_power_fixed_hello_interference_scales(hello_power):
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=8,device='cpu',
        routing_profile='dsdv',overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True,
    )
    net.dims.hello_power_control=1
    _copy_cell(net,'hello_power_setting',(0,1),hello_power)
    out=wp.zeros((1,4),dtype=wp.float32,device='cpu')
    wp.launch(_mixed_data_hello_interference,dim=1,inputs=[net.state,net.dims,out],device='cpu')
    interference_energy, sinr, data_power, measured_hello=map(float,out.numpy()[0])
    assert data_power==pytest.approx(.1,abs=1e-7)
    assert measured_hello==pytest.approx(hello_power,abs=1e-7)
    assert interference_energy==pytest.approx(hello_power*5e-11*100,rel=1e-6)
    expected_sinr=(.1*8e-11)/(4.3895770929e-13+hello_power*5e-11)
    assert sinr==pytest.approx(expected_sinr,rel=1e-6)


def _energy_world(hello_p:float):
    from scripts.gpu.train_fullflow_v336 import SCENARIO,canonical_network_overrides
    from scripts.gpu.hello_power_world_v337 import HelloPowerWorldV337
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    params=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=1,device='cpu',seed=44,**canonical_network_overrides(),
        zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False,
        hello_power_control_v337=True,
    )
    world=HelloPowerWorldV337(params)
    world.step_hello_power(
        wp.zeros((1,6,2),dtype=wp.float32,device='cpu'),
        wp.zeros((1,6),dtype=wp.int32,device='cpu'),
        torch.full((1,6),hello_p),
    )
    return world


def test_battery_extra_hello_energy_is_accounted_with_kahan_precision():
    base=_energy_world(.10)
    high=_energy_world(.50)
    b0=base.buffers['battery'].numpy()[0]
    b1=high.buffers['battery'].numpy()[0]
    c0=base.buffers['battery_comp'].numpy()[0]
    c1=high.buffers['battery_comp'].numpy()[0]
    # Kahan's float32 accumulator retains sub-ULP energy in its compensation.
    # We compare (battery - compensation) in float64 to avoid rounding away mJ.
    effective0=b0.astype(np.float64)-c0.astype(np.float64)
    effective1=b1.astype(np.float64)-c1.astype(np.float64)
    air0=base.network.data['tx_airtime'].numpy()[0,:6]
    air1=high.network.data['tx_airtime'].numpy()[0,:6]
    np.testing.assert_array_equal(air0,air1)
    delta=high.network.data['hello_extra_energy_j'].numpy()[0,:6]
    assert np.all(delta>0)
    np.testing.assert_allclose(effective0-effective1,delta,atol=1e-5,rtol=0)

@wp.kernel
def _same_radio_hello_and_network_ack_probe(
    s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.float32),
):
    e=wp.tid()
    n=d.n_radio
    s.now[e]=0
    s.rx_interf_last_us[e,0]=0
    # Source DSDV may issue a direct PHY ACK sidecar while its MAC is busy.
    s.state[e,1]=wp.int8(ST_TX)
    s.next_hop[e,1]=wp.int8(-1)  # HELLO at 500 mW
    s.frame_tx_power[e,1]=.5
    s.gain[e,1,2]=5.e-11
    s.dsdv_purge_due[e,1+2*n]=1
    s.direct_ack_end[e,1]=100
    s.direct_ack_dst[e,1]=wp.int8(2)
    s.dsdv_purge_due[e,1+3*n]=1  # ACK sidecar source channel
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,100,0.1)
    idx=n+(2*1+1)*n+2
    out[e,0]=s.rx_interf_energy[e,idx]
    out[e,1]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,1,2,1,100,4.3895770929e-13,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,2]=s.frame_tx_power[e,1]


def test_source_network_ack_sidecar_remains_100mw_during_same_sender_500mw_hello():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='dsdv',overlap_weighted_sinr_optin=True)
    net.dims.hello_power_control=1
    out=wp.zeros((1,3),dtype=wp.float32,device='cpu')
    wp.launch(_same_radio_hello_and_network_ack_probe,dim=1,
        inputs=[net.state,net.dims,out],device='cpu')
    interference,ack_sinr,hello_p=map(float,out.numpy()[0])
    assert hello_p==pytest.approx(.5)
    # Main HELLO interferes with the independent direct PHY ACK.
    assert interference==pytest.approx(.5*5e-11*100,rel=1e-6)
    # ACK desired power MUST be 0.1W, never copied from the 0.5W HELLO.
    assert ack_sinr==pytest.approx(
        .1*5e-11/(4.3895770929e-13+.5*5e-11),rel=1e-6)
