"""G07 source-based GCS AoI consistency: freshest gen/time stay paired.

Use the actual Warp packet receiver and its 8-byte DS entry; packet sender's
origin (UAV) is independent from relay's next-hop identity.
"""
from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_TTL_US


@wp.kernel
def g07_rx_data_packet(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,0,d.gcs_id,0,0,0,seq)


def inject_test_packet(net,*,when:int,packet_seq:int,org:int,cid:int,gen:int,
                       pos:int,neg:int=0):
    s=net.data
    wp.to_torch(s['now'])[0]=when
    wp.to_torch(s['q_entries'])[0,0,0]=1
    wp.to_torch(s['q_expiry'])[0,0,0]=when+PKT_TTL_US
    wp.to_torch(s['q_word0'])[0,0,0,0]=(org&0x7) | (cid<<3) | (gen<<12)
    wp.to_torch(s['q_word1'])[0,0,0,0]=(pos&0xffff) | (neg<<16)
    wp.launch(g07_rx_data_packet,dim=1,inputs=[net.state,net.dims,packet_seq],device='cpu')


def test_multisource_out_of_order_older_gen_does_not_refresh_gcs_latest_age():
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=16,k_entries=1,
        device='cpu',routing_profile='dsdv',source_multichannel=True,
        aoi_ewma=True)
    s=net.data
    cid=1
    inject_test_packet(net,when=1000,packet_seq=11,org=0,cid=cid,gen=7,pos=256)
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    first=int(s['gcs_last_rx_us'].numpy()[0,cid])
    assert first==1000
    # Another UAV's evidence is novel, but its generation is older; GCS AoI
    # must remain paired with the freshest generation (=7), not RX time 2000.
    inject_test_packet(net,when=2000,packet_seq=12,org=1,cid=cid,gen=5,pos=512)
    assert int(s['ledger_gen'].numpy()[0,2,1,cid])==5
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==first
    # Same freshest generation with larger counts does NOT overwrite an EWMA
    # immutable origin/cell sample, and does not refresh the latest AoI.
    inject_test_packet(net,when=3000,packet_seq=13,org=0,cid=cid,gen=7,pos=768)
    assert int(s['gcs_latest'].numpy()[0,cid])==7
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==first
    # Identical same-origin generation/count with a new DATA seq still
    # cannot refresh AoI without a new DS entry.
    before=int(s['gcs_last_rx_us'].numpy()[0,cid])
    inject_test_packet(net,when=4000,packet_seq=14,org=0,cid=cid,gen=7,pos=768)
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==before
    assert int(s['overflow'].numpy()[0])==0
    # A truly newer generation must advance both fields as a pair.
    inject_test_packet(net,when=5000,packet_seq=15,org=1,cid=cid,gen=8,pos=640)
    assert int(s['gcs_latest'].numpy()[0,cid])==8
    assert int(s['gcs_last_rx_us'].numpy()[0,cid])==5000
