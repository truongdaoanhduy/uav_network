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



@wp.kernel
def _p3_invalid_multichannel(s:NetworkBuffersV67,d:SimDimsV67):
    s.state[0,0]=wp.int8(ST_TX)
    s.frame_tx_power[0,0]=.2
    s.state[0,1]=wp.int8(ST_IDLE)
    s.dsdv_purge_due[0,0+2*d.n_radio]=3
    s.gain[0,0,1]=.01
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,400,.1,1.e-9)


def test_invalid_main_tx_channel_fails_closed():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device="cpu",
        routing_profile="dsdv",source_multichannel=True)
    n.dims.radio_listen_energy=1
    wp.launch(_p3_invalid_multichannel,1,[n.state,n.dims],device="cpu")
    assert int(n.data["overflow"].numpy()[0])!=0
