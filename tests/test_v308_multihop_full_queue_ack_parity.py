"""V308 TRUE CPU/Warp relay-queue-full custody-ACK comparison; no fake runtime methods.

Scientific scope: UavNetSim routing-layer hop-admission ACK, not IEEE 802.11 MAC.
"""
from zhang_xue.gpu.network_view_v418_finish_tx_v67 import NV418_finish_tx_v67_0,NV418_finish_tx_v67_1,NV418_finish_tx_v67_2,NV418_finish_tx_v67_3,NV418_finish_tx_v67_4,NV418_finish_tx_v67_5,NV418_finish_tx_v67_6,NV418_finish_tx_v67_7
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_IDLE, ST_TX, ST_SIFS, PKT_DATA
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.communication.common import Packet, PKT_DATA as CPU_DATA, PACKET_TTL_US, ST_IDLE as CPU_IDLE, ST_SIFS_ACK
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork

@wp.kernel
def _finish_v308_packet(s: NetworkBuffersV67, d: SimDimsV67):
    _finish_tx_v67(NV418_finish_tx_v67_0(ack_dst=s.ack_dst,ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,ack_origin_gen=s.ack_origin_gen,ack_pid=s.ack_pid,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_extra_energy_j=s.data_extra_energy_j,data_tx_airtime_us=s.data_tx_airtime_us,deadline=s.deadline,delivered_ack_ptr=s.delivered_ack_ptr,delivered_ack_seq=s.delivered_ack_seq,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end,direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392),NV418_finish_tx_v67_1(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_last_nh=s.dsdv_last_nh,dsdv_purge_due=s.dsdv_purge_due,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,gcs_last_rx_us=s.gcs_last_rx_us),NV418_finish_tx_v67_2(gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq,hello_extra_energy_j=s.hello_extra_energy_j,hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us),NV418_finish_tx_v67_3(hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,hello_tx_airtime_us=s.hello_tx_airtime_us,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s,mission_epoch_us=s.mission_epoch_us,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx),NV418_finish_tx_v67_4(pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,pending_word0=s.pending_word0,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid),NV418_finish_tx_v67_5(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,radio_alive=s.radio_alive,received_pid=s.received_pid,received_ptr=s.received_ptr,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz),NV418_finish_tx_v67_6(rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_bench_delivered=s.source_bench_delivered,source_bench_enabled=s.source_bench_enabled,state=s.state,stats_control_generated_v312=s.stats_control_generated_v312,stats_drop=s.stats_drop,stats_e2e=s.stats_e2e),NV418_finish_tx_v67_7(stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_loop=s.stats_loop,stats_mac_ack=s.stats_mac_ack,stats_peer=s.stats_peer,stats_ttl=s.stats_ttl,tx_airtime=s.tx_airtime,tx_arrival_next=s.tx_arrival_next,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),d,0,0,1e-12,3.9810717)

def put(net,key,idx,value):
    wp.to_torch(net.data[key])[idx]=value

def warp_fixture(device,full):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=1 if full else 2,device=device)
    for name,idx,value in [
        ("now",(0,),1000),("state",(0,0),ST_TX),("state",(0,1),ST_IDLE),
        ("active_slot",(0,0),0),("next_hop",(0,0),1),("tx_pkt_id",(0,0),17),
        ("q_order",(0,0,0),0),("q_used",(0,0,0),1),("q_count",(0,0),1),
        ("q_pid",(0,0,0),17),("q_src",(0,0,0),0),
        ("q_dst",(0,0,0),2),("q_type",(0,0,0),PKT_DATA),
        ("q_seq",(0,0,0),1),("q_entries",(0,0,0),1),
        ("q_word0",(0,0,0,0),4096),("q_word1",(0,0,0,0),1),
        ("q_expiry",(0,0,0),10_000_000),("q_visited",(0,0,0),1),
        ("rx_lock",(0,1),0),("rx_sig",(0,1),10.0),
        ("rx_interf",(0,1),0.0),("gain",(0,0,1),1.0),
    ]:put(n,name,idx,value)
    if full:
        for name,idx,value in [
            ("q_order",(0,1,0),0),("q_used",(0,1,0),1),
            ("q_count",(0,1),1),
        ]:put(n,name,idx,value)
    return n

def cpu_fixture(full,flag=True):
    n=SevenRadioCsmaCaNetwork(num_uavs=2,queue_cap=1 if full else 2,
        tx_power_w=0.1,buildings=(),blackout_centers=(),
        cpu_ack_requires_relay_admission_optin=flag)
    n.reset(np.array([[0.,0.,50.],[100.,0.,50.],[200.,0.,0.]]),episode_id=1)
    n.radios[0].active_next_hop=1
    if full:
        d=Packet(pkt_id=99,episode_id=1,pkt_type=CPU_DATA,app_src=1,app_dst=2,
            app_seq=99,create_us=0,expire_us=PACKET_TTL_US)
        assert n._enqueue_packet_internal(1,d)
    n.radios[1].mac_state=CPU_IDLE
    return n

def packet():
    return Packet(pkt_id=17,episode_id=1,pkt_type=CPU_DATA,app_src=0,app_dst=2,
        app_seq=1,create_us=0,expire_us=PACKET_TTL_US,visited_mask=1)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("full", [True,False])
def test_v308_cpu_gpu_hop_admission_ACK_parity(device,full):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("CUDA unavailable")
    g=warp_fixture(device,full)
    c=cpu_fixture(full,flag=True)
    wp.launch(_finish_v308_packet,dim=1,inputs=[g.state,g.dims],device=device)
    c._handle_rx_frame(rx=1,prev_hop=0,pkt=packet())
    g_state=int(g.data["state"].numpy()[0,1])
    c_acked=c.radios[1].mac_state==ST_SIFS_ACK
    assert (g_state==ST_SIFS)==c_acked== (not full)
    assert int(g.data["stats_drop"].numpy()[0])==(1 if full else 0)
    assert (17 in c.radios[1].dedup_ids)==(not full)
    assert int(g.data["q_count"].numpy()[0,1])==(1 if full else 1)
    if full:
        assert c.radios[1].ack_pend_pkt_id==-1
    else:
        assert c.radios[1].ack_pend_pkt_id==17
