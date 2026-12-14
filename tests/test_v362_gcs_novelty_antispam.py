"""GCS reward must pay each newly accepted DS observation only once.

The real Warp DATA receiver is called with DIFFERENT packet seq numbers but
identical origin/cell/generation/counts to model lost E2E ACK + new DATA.
Packet PDR counters intentionally remain independent of DS-information credit.
"""
from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_TTL_US


@wp.kernel
def _accept_data_v362(s:NetworkBuffersV67,d:SimDimsV67,e:int,src:int,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,e,d.gcs_id,src,0,src,seq)


def _network(envs=1):
    return WarpCompressedRadioNetworkV67(envs,num_uavs=2,grid_w=2,
        q_cap=16,k_entries=3,device='cpu',routing_profile='dsdv',
        source_multichannel=True,aoi_ewma=True)


def _arr(net,key):return wp.to_torch(net.data[key])


def _deliver(net,*,e=0,src=0,seq=1,entries=((0,1,5,2,0),),t=1000000):
    s=net.data
    _arr(net,'now')[e]=t
    _arr(net,'q_entries')[e,src,0]=len(entries)
    _arr(net,'q_expiry')[e,src,0]=t+PKT_TTL_US
    for k,(origin,cid,gen,pos,neg) in enumerate(entries):
        _arr(net,'q_word0')[e,src,0,k]=(origin&7)|(cid<<3)|(gen<<12)
        _arr(net,'q_word1')[e,src,0,k]=(pos&65535)|(neg<<16)
    wp.launch(_accept_data_v362,dim=1,
              inputs=[net.state,net.dims,e,src,seq],device='cpu')


def test_new_seq_old_evidence_does_not_mint_information_reward():
    net=_network()
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==0
    _deliver(net,seq=11,entries=((0,1,5,2,0),),t=1_000_000)
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==1
    t0=int(net.data['gcs_last_rx_us'].numpy()[0,1])
    for t,seq in ((12_000_000,12),(23_000_000,13)):
        _deliver(net,seq=seq,entries=((0,1,5,2,0),),t=t)
        assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==1
        assert int(net.data['gcs_last_rx_us'].numpy()[0,1])==t0
    assert int(net.data['stats_gcs'].numpy()[0])==3
    assert int(net.data['ledger_pos'].numpy()[0,2,0,1])==2
    assert int(net.data['ledger_gen'].numpy()[0,2,0,1])==5


def test_newer_generation_without_new_sensor_count_gives_zero_new_credit():
    net=_network()
    _deliver(net,seq=11,entries=((0,1,5,2,0),))
    _deliver(net,seq=12,entries=((0,1,6,2,0),),t=1_200_000)
    assert int(net.data['ledger_gen'].numpy()[0,2,0,1])==6
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==1
    assert int(net.data['stats_gcs'].numpy()[0])==2
    _deliver(net,seq=13,entries=((0,1,7,3,0),),t=1_400_000)
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==2


def test_mixed_duplicate_and_independent_entries_only_credits_new():
    net=_network()
    _deliver(net,seq=11,entries=((0,1,5,2,0),))
    _deliver(net,seq=12,t=1_200_000,entries=(
        (0,1,5,2,0),  # same record repackaged
        (1,1,5,0,1),  # independent UAV1 observation same cell
        (0,2,6,0,2),  # independent cell observed by UAV0
    ))
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==3
    assert int(net.data['stats_gcs'].numpy()[0])==2
    _deliver(net,seq=13,t=1_400_000,entries=((1,1,5,0,1),))
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==3
    assert int(net.data['stats_gcs'].numpy()[0])==3


def test_later_stale_generation_never_earns_credit():
    net=_network()
    _deliver(net,seq=11,entries=((0,1,9,5,0),))
    _deliver(net,seq=12,entries=((0,1,8,2,0),),t=1_200_000)
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==1
    assert int(net.data['ledger_gen'].numpy()[0,2,0,1])==9


def test_exact_packet_duplicate_is_still_acked_without_extra_info_reward():
    net=_network()
    _deliver(net,seq=11,entries=((0,1,5,2,0),))
    _deliver(net,seq=11,entries=((0,1,5,2,0),),t=1_200_000)
    assert int(net.data['stats_gcs'].numpy()[0])==1
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==1
    assert int(net.data['q_count'].numpy()[0,2])==2  # duplicate receives ACK too


def test_novelty_counter_is_selectively_reset_per_episode():
    net=_network(envs=2)
    _deliver(net,e=0,seq=11)
    _deliver(net,e=1,seq=22)
    assert net.data['gcs_novel_evidence_v362'].numpy().tolist()==[1,1]
    net.reset(np.array([1,0],np.uint8))
    assert net.data['gcs_novel_evidence_v362'].numpy().tolist()==[0,1]


def test_reward_helper_zero_for_duplicate_packets_even_with_positive_delivery_count():
    from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362
    mission=torch.tensor([1.,0.])
    got=_reward_from_novel_gcs_evidence_v362(
        mission,torch.tensor([0.,2.]),torch.zeros(2),torch.zeros(2),torch.zeros(2))
    torch.testing.assert_close(got,torch.tensor([1.,4.]))


def test_replay_packet_reward_does_not_implicitly_depend_on_pdr():
    from scripts.gpu.train_joint_radio_v345 import _reward_from_novel_gcs_evidence_v362
    mission=torch.tensor([0.3,0.3]);new=torch.zeros(2)
    received_old_packets=torch.tensor([0.,99.])
    # The information reward helper intentionally has no delivery-count input.
    for _ in received_old_packets:
        out=_reward_from_novel_gcs_evidence_v362(mission,new,torch.zeros(2),
                                                 torch.tensor([.05,.05]),torch.tensor([1.,1.]))
        torch.testing.assert_close(out,mission-.5-.02)


def test_real_joint_actor_world_reports_gcs_novelty_separately_from_pdr():
    from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
    rec=run_joint_radio_cpu_v345(envs=4,steps=10,seed=44,batch_size=8,
        learning_starts=2,updates_per_step=1,epsilon=.3,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert rec['gcs_packet_reward_disabled_v362'] is True
    assert rec['gcs_delivered']>0
    assert rec['gcs_novel_evidence']>0
    assert rec['gcs_information_reward_total']==2.0*rec['gcs_novel_evidence']
    # V364 legacy output gcs_novel_evidence is a count-delta under MAX;
    # packet capacity only bounds the separate number of accepted entries.
    assert rec['gcs_accepted_entries']<=rec['gcs_delivered']*62
    assert rec['losses_finite'] and rec['mac_overflow_worlds']==0
    assert rec['zhang_eq27_28_integrated']


@wp.kernel
def _relay_accept_data_v362(s:NetworkBuffersV67,d:SimDimsV67,e:int,tx_node:int,src:int,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,e,d.gcs_id,tx_node,0,src,seq)


def test_same_original_evidence_through_different_radio_relay_is_not_new():
    net=_network()
    _deliver(net,e=0,src=0,seq=11,entries=((0,1,5,2,0),),t=1_000_000)
    s=net.data
    _arr(net,'now')[0]=1_200_000
    _arr(net,'q_entries')[0,1,0]=1
    _arr(net,'q_expiry')[0,1,0]=1_200_000+PKT_TTL_US
    _arr(net,'q_word0')[0,1,0,0]=(0&7)|(1<<3)|(5<<12)
    _arr(net,'q_word1')[0,1,0,0]=2
    wp.launch(_relay_accept_data_v362,dim=1,
              inputs=[net.state,net.dims,0,1,0,12],device='cpu')
    assert int(s['stats_gcs'].numpy()[0])==2
    assert int(s['gcs_novel_evidence_v362'].numpy()[0])==1
    assert int(s['ledger_pos'].numpy()[0,2,0,1])==2
