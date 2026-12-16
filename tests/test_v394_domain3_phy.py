"""D3 PHY/802.11b physical semantics, RED/GREEN Warp CPU verification."""
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67,ST_TX,ST_IDLE
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384,_source_frame_sinr_v319
from zhang_xue.gpu.kernels.phy_v67 import _in_blackout_v67
from zhang_xue.gpu.kernels.phy_motion_v330 import apply_source_snapshot_policy_v330


def _net(n=3,multi=False):
    x=WarpCompressedRadioNetworkV67(1,num_uavs=n,grid_w=2,device='cpu',
                routing_profile='dsdv',source_multichannel=multi)
    x.dims.radio_listen_energy=1
    return x


@wp.kernel
def _d3_exposure(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32),
                 tx_ch:int,other_ch:int,turn_off:int):
    s.radio_alive[0,0]=wp.uint8(1)
    s.radio_alive[0,1]=wp.uint8(1)
    s.radio_alive[0,2]=wp.uint8(1)
    s.state[0,0]=wp.int8(ST_TX)
    s.state[0,1]=wp.int8(ST_TX)
    s.next_hop[0,0]=wp.int8(2)
    s.next_hop[0,1]=wp.int8(2)
    s.frame_tx_power[0,0]=.1
    s.frame_tx_power[0,1]=.2
    s.dsdv_purge_due[0,0+2*d.n_radio]=tx_ch
    s.dsdv_purge_due[0,1+2*d.n_radio]=other_ch
    s.gain[0,0,2]=.001
    s.gain[0,1,2]=.002
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,50,.1,1.e-9)
    if turn_off!=0:
        s.radio_alive[0,1]=wp.uint8(0)
        s.gain[0,1,2]=0.0
        s.state[0,1]=wp.int8(ST_IDLE)
        s.gain[0,0,2]=.001
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,100,.1,1.e-9)
    out[0]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,0,0,2,0,100,1.e-5,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[0])
    out[1]=s.rx_interf_energy[0,d.n_radio+2*d.n_radio*0+2]
    out[2]=s.rx_rf_exposure_v383[0,d.n_radio+2*d.n_radio*0+2]


@pytest.mark.parametrize('channels,interf',[((3,7),True),((3,8),False),((1,1),True)])
def test_d3_01_03_integrate_actual_gain_and_general_overlap(channels,interf):
    n=_net(2,True)
    out=wp.zeros(3,dtype=wp.float32,device='cpu')
    wp.launch(_d3_exposure,1,[n.state,n.dims,out,*channels,1],device='cpu')
    signal=.1*.001
    interference=.2*.002*.5 if interf else 0.
    assert float(out.numpy()[0])==pytest.approx(signal/(1.e-5+interference),rel=3e-5)
    assert float(out.numpy()[1])==pytest.approx(interference*100,abs=1.e-6)
    assert float(out.numpy()[2])==pytest.approx(signal*100,abs=1.e-6)


@wp.kernel
def _d3_listen_single(s:NetworkBuffersV67,d:SimDimsV67):
    s.state[0,0]=wp.int8(ST_TX)
    s.frame_tx_power[0,0]=.2
    s.state[0,1]=wp.int8(ST_IDLE)
    s.dsdv_purge_due[0,0+2*d.n_radio]=6
    s.gain[0,0,1]=.01
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,400,.1,1.e-9)


def test_d3_03_half_duplex_rx_energy_covers_each_nonoverlapping_channel():
    n=_net(2,True)
    n.dims.radio_listen_energy=1
    wp.launch(_d3_listen_single,1,[n.state,n.dims],device='cpu')
    # V408: an idle receiver may decode/observe frames on 6/11 even
    # when its idle TX CCA default is channel 1; do not underbill RX PA.
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,1])==400


@wp.kernel
def _d3_blackout_probe(bo:wp.array2d(dtype=wp.int32),stride:int,radius:int,
                            out:wp.array(dtype=wp.int32)):
    out[0]=_in_blackout_v67(75.,125.,20,50.,bo,2,radius,0,stride,0)


def test_d3_07_shared_per_building_radius_with_zero_stride():
    bo=wp.array(np.array([[1,1,1],[12,12,4]],np.int32),device='cpu')
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(_d3_blackout_probe,1,[bo,0,0,out],device='cpu')
    assert int(out.numpy()[0])==1



def test_d3_02_immediate_blackout_flip_without_100ms_wait():
    n=_net(2)
    rf=wp.zeros((1,3,3),dtype=wp.float32,device='cpu')
    cp=wp.zeros((1,3,3),dtype=wp.float32,device='cpu')
    lt=wp.full((1,3,3),-1,dtype=wp.int32,device='cpu')
    le=wp.zeros((1,3,3),dtype=wp.int32,device='cpu')
    xy=wp.zeros((1,3,3,3),dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    # kernel called separately on each (tx,rx) cell; setup via Torch then launch
    s=n.data
    s['gain'].numpy()[0,0,1]=.1
    cp.numpy()[0,0,1]=0.
    lt.numpy()[0,0,1]=500
    s['now'].numpy()[0]=1000
    wp.launch(apply_source_snapshot_policy_v330,(1,3,3),inputs=[n.state,rf,cp,lt,le,xy,xy,blocked],device='cpu')
    assert float(s['gain'].numpy()[0,0,1])==0.


def test_d3_20_outside_manhattan_blackout_is_not_boundary_cell():
    from zhang_xue.communication.common import is_in_blackout
    cells=[(0,0,2),(19,19,2)]
    for x,y in [(-10.,25.),(1000.01,975.),(25.,-1.),(975.,1000.01)]:
        assert not is_in_blackout((x,y),cells,shape='manhattan')
    assert is_in_blackout((25.,25.),cells,shape='manhattan')
    assert is_in_blackout((975.,975.),cells,shape='manhattan')


def test_d3_11_cpu_reference_latched_radio_power_alive_and_channel():
    from zhang_xue.environment.configuration import EnvConfigV54
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from zhang_xue.communication.common import ST_TX_DATA
    env=ZhangXue7NodePacketEnv(EnvConfigV54(),seed=44)
    n=env.net
    n.source_multichannel=True
    n.radio_alive[:]=True
    n.chan_gain[:]=0.
    n.chan_gain[0,2]=.001
    n.radios[0].mac_state=ST_TX_DATA
    n.radios[0].tx_channel_id=6
    n.radios[0].tx_frame_power_w=.2
    n.tx_power_per_radio[0]=.5
    assert n._aggregate_rx_power_at(2,6)==pytest.approx(.0002)
    assert n._aggregate_rx_power_at(2,1)==pytest.approx(0.)
    assert n._compute_interference_at(2,1,6)==pytest.approx(.0002)
    n.radio_alive[0]=False
    assert n._aggregate_rx_power_at(2,6)==0.
    assert n._compute_interference_at(2,1,6)==0.


@wp.kernel
def _d3_sidecar_probe(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32)):
    s.state[0,0]=wp.int8(ST_IDLE)
    s.direct_ack_end[0,0]=400
    s.direct_ack_dst[0,0]=wp.int8(2)
    s.direct_ack_power_v392[0,0]=.5
    s.dsdv_purge_due[0,0+3*d.n_radio]=6
    s.gain[0,0,2]=.01
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,100,.1,1.e-9)
    out[0]=s.rx_rf_exposure_v383[0,d.n_radio+1*d.n_radio+2]
    out[1]=s.rx_interf_energy[0,d.n_radio+1*d.n_radio+2]


def test_d3_04_sidecar_energy_uses_latched_power_not_fallback():
    n=_net(2,True)
    n.dims.ack_power_control_v392=1
    out=wp.zeros(2,dtype=wp.float32,device='cpu')
    wp.launch(_d3_sidecar_probe,1,[n.state,n.dims,out],device='cpu')
    assert out.numpy().tolist()==pytest.approx([.5,0.],abs=1e-6)


@wp.kernel
def _d3_dead_target_sinr(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32)):
    tx=0;rx=2;idx=d.n_radio+(2*tx)*d.n_radio+rx
    s.rx_rf_exposure_v383[0,idx]=30.
    s.rx_interf_energy[0,idx]=0.
    s.radio_alive[0,tx]=wp.uint8(0)
    out[0]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,0,tx,rx,0,100,1.e-5,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[0])


def test_d3_21_dead_tx_must_not_decode_old_signal():
    n=_net(2,True)
    out=wp.zeros(1,dtype=wp.float32,device='cpu')
    wp.launch(_d3_dead_target_sinr,1,[n.state,n.dims,out],device='cpu')
    assert float(out.numpy()[0])==0.


@pytest.mark.parametrize('uavs',[4,8])
def test_d3_14_gcs_antenna_and_prediction_not_fixed_six(uavs):
    from zhang_xue.gpu.kernels.gcs_rf_v323 import build_rf_positions_v323
    from zhang_xue.gpu.kernels.phy_motion_v330 import predict_rf_pose_clamped_v396
    n=WarpCompressedRadioNetworkV67(1,num_uavs=uavs,grid_w=2,device='cpu',routing_profile='dsdv')
    k=uavs+1
    pos=wp.zeros((1,k,3),dtype=wp.float32,device='cpu')
    pos.numpy()[0,:,0]=995.
    pos.numpy()[0,:,1]=50.
    rf=wp.zeros((1,k,3),dtype=wp.float32,device='cpu')
    wp.launch(build_rf_positions_v323,(1,k),[pos,rf,7.],device='cpu')
    assert float(rf.numpy()[0,uavs,2])==pytest.approx(7.)
    assert np.all(rf.numpy()[0,:uavs,2]==0.)
    candidates=wp.full((1,uavs,2),20.,dtype=wp.float32,device='cpu')
    batt=wp.full((1,uavs),100.,dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    wp.launch(predict_rf_pose_clamped_v396,(1,k),[pos,candidates,batt,blocked,rf,n.state,.5,1.,7.,1000.,1],device='cpu')
    np.testing.assert_allclose(rf.numpy()[0,:uavs,0],1000.,atol=1e-7)
    assert float(rf.numpy()[0,uavs,0])==pytest.approx(995.)
    assert float(rf.numpy()[0,uavs,2])==pytest.approx(7.)
    wp.launch(predict_rf_pose_clamped_v396,(1,k),[pos,candidates,batt,blocked,rf,n.state,.5,1.,7.,1000.,0],device='cpu')
    np.testing.assert_allclose(rf.numpy()[0,:uavs,0],1005.,atol=1e-7)
