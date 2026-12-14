"""Use real TX start and event execution, without assigning frame_tx_power."""
from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from zhang_xue.gpu.kernels.mac_v67 import _start_v67, _v337_main_tx_w
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from tests.test_v337_tx_packet_power_audit import _network_for_data

@wp.kernel
def start_mac_ack(s: NetworkBuffersV67,d: SimDimsV67,out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    _start_v67(NV418_start_v67_0(ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_offer_pose=s.hello_offer_pose),NV418_start_v67_1(hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry),NV418_start_v67_2(route_hop=s.route_hop,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state),NV418_start_v67_3(stats_retransmit_started_v393=s.stats_retransmit_started_v393,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current),d,e,0,120,1,1,1,0.5,1.0,4.389577e-13,4.0,wp.uint32(0))
    out[e,0]=s.frame_tx_power[e,0]
    out[e,1]=_v337_main_tx_w(s.frame_tx_power,s.state,d,e,0,0.5)

@pytest.mark.parametrize('explicit',[None,.1,.5])
def test_mac_ack_inherits_current_power_unless_explicitly_configured(explicit):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,routing_profile='dsdv',device='cpu')
    if explicit is not None:
        n.dims.ack_tx_power_w=explicit
    out=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    wp.launch(start_mac_ack,dim=1,inputs=[n.state,n.dims,out],device='cpu')
    np.testing.assert_allclose(out.numpy(),.5 if explicit is None else explicit,rtol=1e-6)

def test_direct_phy_ack_default_inherits_tx_power_in_real_mac():
    n=_network_for_data()
    n.dims.hello_power_control=0
    n.set_channel_gain(np.array([[[0.,1e-11],[1e-11,0.]]],np.float32))
    for _ in range(150):
        n.step(duration_us=40,max_events=10000,tx_power_w=.5)
    assert int(n.data['stats_gcs'].numpy()[0]) == 1
    assert int(n.data['source_direct_ack_phy_ok'].numpy()[0]) >= 1
    assert int(n.data['source_direct_ack_phy_fail'].numpy()[0]) == 0
    assert int(n.data['stats_retry'].numpy()[0]) == 0
