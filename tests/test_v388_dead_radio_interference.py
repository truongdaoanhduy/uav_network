"""A dead radio's stale main/sidecar state must stop contributing future RF."""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319,_source_frame_sinr_v319

@wp.kernel
def die_mid_frame(s:NetworkBuffersV67,d:SimDimsV67,ack:int,dead_initially:int,out:wp.array(dtype=wp.float32)):
    s.state[0,0]=wp.int8(ST_TX);s.next_hop[0,0]=wp.int8(2);s.frame_tx_power[0,0]=.1
    s.gain[0,0,2]=.001;s.gain[0,1,2]=.001;s.frame_tx_power[0,1]=.1
    if ack!=0:
        s.direct_ack_end[0,1]=100;s.direct_ack_dst[0,1]=wp.int8(2)
    else:
        s.state[0,1]=wp.int8(ST_TX);s.next_hop[0,1]=wp.int8(2)
    if dead_initially!=0:s.radio_alive[0,1]=wp.uint8(0)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,0,50,.1)
    s.radio_alive[0,1]=wp.uint8(0)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,0,100,.1)
    out[0]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,0,0,2,0,100,.00001,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[0])
    out[1]=s.rx_interf_energy[0,d.n_radio+2]

@pytest.mark.parametrize('ack',[False,True])
@pytest.mark.parametrize('dead_initially',[False,True])
def test_dead_interferer_contributes_only_the_prefix_it_was_alive(ack,dead_initially):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    out=wp.zeros(2,dtype=wp.float32,device='cpu')
    wp.launch(die_mid_frame,1,inputs=[n.state,n.dims,int(ack),int(dead_initially),out],device='cpu')
    ratio=0.0 if dead_initially else .5
    assert out.numpy()[0]==pytest.approx(.0001/(.00001+.0001*ratio),rel=2e-6)
    assert out.numpy()[1]==pytest.approx(.0001*100*ratio,abs=2e-8)
