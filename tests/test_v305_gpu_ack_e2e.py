"""Real-Warp CPU/CUDA packet admission and E2E DS watermark regression.

No oracle changes: source generates evidence, GCS receives a real packed
DATA, application ACK advances the SAME packet's pending snapshot.
"""
from zhang_xue.gpu.network_view_v418_finish_tx_v67 import NV418_finish_tx_v67_0,NV418_finish_tx_v67_1,NV418_finish_tx_v67_2,NV418_finish_tx_v67_3,NV418_finish_tx_v67_4,NV418_finish_tx_v67_5,NV418_finish_tx_v67_6,NV418_finish_tx_v67_7
from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67,_deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_SIFS,ST_TX,ST_WAIT_ACK

@wp.kernel
def _rx_frame(s:NetworkBuffersV67,d:SimDimsV67):
    _finish_tx_v67(NV418_finish_tx_v67_0(ack_dst=s.ack_dst,ack_extra_energy_j_v392=s.ack_extra_energy_j_v392,ack_origin_gen=s.ack_origin_gen,ack_pid=s.ack_pid,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_extra_energy_j=s.data_extra_energy_j,data_tx_airtime_us=s.data_tx_airtime_us,deadline=s.deadline,delivered_ack_ptr=s.delivered_ack_ptr,delivered_ack_seq=s.delivered_ack_seq,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,direct_ack_dst=s.direct_ack_dst,direct_ack_due=s.direct_ack_due,direct_ack_end=s.direct_ack_end,direct_ack_pid=s.direct_ack_pid,direct_ack_power_v392=s.direct_ack_power_v392),NV418_finish_tx_v67_1(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,dsdv_feed_poll_phase=s.dsdv_feed_poll_phase,dsdv_last_nh=s.dsdv_last_nh,dsdv_purge_due=s.dsdv_purge_due,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,gcs_last_rx_us=s.gcs_last_rx_us),NV418_finish_tx_v67_2(gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq,hello_extra_energy_j=s.hello_extra_energy_j,hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us),NV418_finish_tx_v67_3(hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,hello_tx_airtime_us=s.hello_tx_airtime_us,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s,mission_epoch_us=s.mission_epoch_us,next_hop=s.next_hop,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx),NV418_finish_tx_v67_4(pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,pending_word0=s.pending_word0,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid),NV418_finish_tx_v67_5(q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,radio_alive=s.radio_alive,received_pid=s.received_pid,received_ptr=s.received_ptr,retries=s.retries,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz),NV418_finish_tx_v67_6(rx_corrupt=s.rx_corrupt,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_bench_delivered=s.source_bench_delivered,source_bench_enabled=s.source_bench_enabled,state=s.state,stats_control_generated_v312=s.stats_control_generated_v312,stats_drop=s.stats_drop,stats_e2e=s.stats_e2e),NV418_finish_tx_v67_7(stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_loop=s.stats_loop,stats_mac_ack=s.stats_mac_ack,stats_peer=s.stats_peer,stats_ttl=s.stats_ttl,tx_airtime=s.tx_airtime,tx_arrival_next=s.tx_arrival_next,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current,wait_ack_deadline=s.wait_ack_deadline,wait_ack_nh=s.wait_ack_nh,wait_ack_pid=s.wait_ack_pid),d,0,0,1e-12,3.9810717)

@wp.kernel
def _deliver_gcs_e2e(s:NetworkBuffersV67,d:SimDimsV67,seq:int,slot:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,0,d.gcs_id,0,slot,0,seq)

@wp.kernel
def _deliver_ack_to_origin(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,0,d.gcs_id,seq)

def _set(s,k,index,value):
    wp.to_torch(s[k])[index]=value

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('rejection',['hop','loop','queue','admit','duplicate'])
def test_admission_and_ack_reject_on_actual_device(device,rejection):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=1 if rejection in ('queue','duplicate') else 2,device=device)
    s=net.data
    for key,index,val in [
        ('now',(0,),1000),('state',(0,0),ST_TX),('state',(0,1),0),
        ('active_slot',(0,0),0),('next_hop',(0,0),1),('tx_pkt_id',(0,0),17),
        ('q_order',(0,0,0),0),('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_pid',(0,0,0),17),('q_src',(0,0,0),0),('q_dst',(0,0,0),2),
        ('q_type',(0,0,0),0),('q_seq',(0,0,0),123),('q_entries',(0,0,0),1),
        ('q_word0',(0,0,0,0),3<<12),('q_word1',(0,0,0,0),1),
        ('q_expiry',(0,0,0),10000000),('q_visited',(0,0,0),1),
        ('rx_lock',(0,1),0),('rx_sig',(0,1),10.),
        ('rx_interf',(0,1),0.),('gain',(0,0,1),1.),
    ]: _set(s,key,index,val)
    if rejection=='hop':_set(s,'q_hops',(0,0,0),int(net.dims.max_hops))
    if rejection=='loop':_set(s,'q_visited',(0,0,0),3)
    if rejection in ('queue','duplicate'):
        for key,index,val in [
            ('q_order',(0,1,0),0),('q_used',(0,1,0),1),('q_count',(0,1),1),
        ]:_set(s,key,index,val)
    if rejection=='duplicate':_set(s,'received_pid',(0,1,0),17)
    wp.launch(_rx_frame,dim=1,inputs=[net.state,net.dims],device=device)
    state=int(s['state'].numpy()[0,1])
    count=int(s['q_count'].numpy()[0,1])
    expected_ack=rejection in ('admit','duplicate')
    assert (state==ST_SIFS)==expected_ack,(device,rejection,state,count)
    assert count==(1 if rejection in ('admit','queue','duplicate') else 0)
    assert int(s['state'].numpy()[0,0])==ST_WAIT_ACK


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_packed_data_gcs_and_delayed_e2e_ack(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device)
    s=net.data
    gcs=2
    # Source own-origin evidence on grid cell 1 at generation 4.
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,1),4)
    _set(s,'ledger_pos',(0,0,0,1),256)
    _set(s,'ledger_neg',(0,0,0,1),0)
    dst=wp.array(np.array([[gcs,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    assert int(s['pending_valid'].numpy()[0,0,1])==1
    seq=int(s['pending_seq'].numpy()[0,0,1])
    assert int(s['q_count'].numpy()[0,0])==1
    wp.launch(_deliver_gcs_e2e,dim=1,inputs=[net.state,net.dims,seq,0],device=device)
    assert int(s['ledger_gen'].numpy()[0,gcs,0,1])==4
    assert int(s['stats_gcs'].numpy()[0])==1
    # GCS already possesses the evidence but source watermark has NOT
    # been advanced until it actually receives E2E ACK.
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])<4
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])==4
    assert int(s['pending_valid'].numpy()[0,0,1])==0
    # Duplicate ACK cannot move watermark backward or count twice.
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])==4
    assert int(s['stats_e2e'].numpy()[0])==1


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_gcs_duplicate_data_after_lost_e2e_ack_is_idempotent(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,device=device)
    s=net.data
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,1),7)
    _set(s,'ledger_pos',(0,0,0,1),512)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    seq=int(s['pending_seq'].numpy()[0,0,1])
    for _ in range(2):
        wp.launch(_deliver_gcs_e2e,dim=1,inputs=[net.state,net.dims,seq,0],device=device)
    assert int(s['ledger_gen'].numpy()[0,2,0,1])==7
    assert int(s['ledger_pos'].numpy()[0,2,0,1])==512
    assert int(s['stats_gcs'].numpy()[0])==1
    assert int(s['q_count'].numpy()[0,2])==2 # retransmitted E2E ACKs
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,1])==7
