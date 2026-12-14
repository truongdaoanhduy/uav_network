"""RED/GREEN: V364 real production MAX, no duplicate GCS/peer information rewards.

Independent oracle: Zhang Eq.(16) MAX of positive and negative counts, not
MAX of DS masses; 2 independent 1-positive origins => mF=.8, not .96.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3

import numpy as np
import pytest
import torch
import warp as wp

from dataclasses import replace
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345 as _create_radio_energy_world_v345
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

def make_radio_energy_world_v345(**kw):
    """Historical Zhang-only ablation: do not apply newer Xue-C3 reward gate."""
    world=_create_radio_energy_world_v345(**kw)
    world.params=replace(world.params,enforce_xue_blackout_c3_v395=False,
        zhang_require_truth_v395=False,zhang_once_per_cell_v387=False)
    return world

def _network(envs=1):
    """Historical V364 packets encode integer raw counts, not UQ8.8."""
    return WarpCompressedRadioNetworkV67(envs,num_uavs=2,grid_w=2,
        q_cap=16,k_entries=3,device='cpu',routing_profile='dsdv',
        source_multichannel=True,aoi_ewma=False)

from scripts.gpu.train_joint_radio_v345 import run_joint_radio_cpu_v345
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from tests.test_v362_gcs_novelty_antispam import _arr, PKT_TTL_US
from zhang_xue.gpu.kernels.mission_v79_kernels import _fuse_uq88_v364


@wp.kernel
def _probe_gcs_v364(s:NetworkBuffersV67,d:SimDimsV67,cid:int,out:wp.array2d(dtype=wp.float32)):
    m=_fuse_uq88_v364(s,0,d.gcs_id,cid,1,wp.float64(-1.6094379124341003),wp.float64(-1.6094379124341003),0.0,1,1)
    out[0,0]=m[0];out[0,1]=m[1];out[0,2]=m[2]


@wp.kernel
def _deliver_peer_v364(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,0,1,0,0,0,seq)


def test_production_factory_is_max_and_legacy_explicitly_sum():
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    base=make_world_params(envs=1,steps=12,seed=44)
    assert base.zhang_max_fusion_v364 is False
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    assert world.params.zhang_max_fusion_v364 is True
    assert world.params.static_raw_count and world.params.ds_aoi_eta==0
    old=make_radio_energy_world_v345(envs=1,seed=44,enabled=False,zhang_max_fusion_v364=False)
    assert old.params.zhang_max_fusion_v364 is False


def test_belief_max_for_actor_and_gcs_not_sum_2_origins():
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    net=world.network.data
    xy=world.buffers['positions'].numpy()[0,0,:2]
    cid=int(xy[1]//50)*20+int(xy[0]//50)
    for recv in (0,6):
        for org in (0,1):
            wp.to_torch(net['ledger_pos'])[0,recv,org,cid]=1
            wp.to_torch(net['ledger_neg'])[0,recv,org,cid]=0
            wp.to_torch(net['ledger_gen'])[0,recv,org,cid]=1
    local=local_ds_from_world_v280(world,learner_device='cpu')
    assert float(local[0,0,0])==pytest.approx(.8,abs=1e-6)
    assert float(local[0,0,1])==pytest.approx(.2,abs=1e-6)
    out=wp.zeros((1,3),dtype=wp.float32,device='cpu')
    wp.launch(_probe_gcs_v364,dim=1,inputs=[world.network.state,world.network.dims,cid,out],device='cpu')
    assert float(out.numpy()[0,0])==pytest.approx(.8,abs=1e-6)


def test_zhang_eq27_eq28_real_team_uses_max_not_sum():
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    net=world.network.data
    cid=70
    for u in (0,1):
        wp.to_torch(net['ledger_pos'])[0,u,u,cid]=1
        wp.to_torch(net['ledger_gen'])[0,u,u,cid]=1
    apply_zhang_reward_v288(world)
    assert float(world.buffers['v288_cognitive_bonus'].numpy()[0])==pytest.approx(24.,abs=1e-3)
    assert int(world.buffers['v288_discoveries'].numpy()[0])==0
    assert float(world.buffers['v288_discovery_bonus'].numpy()[0])==0.


def test_legacy_sum_world_unchanged_for_comparison_and_frozen_baselines():
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    p=make_world_params(envs=1,steps=12,seed=44)
    assert p.zhang_max_fusion_v364 is False
    w=WarpParallelMissionV288(replace(p,r_tp=0.0,
        enforce_xue_blackout_c3_v395=False,zhang_require_truth_v395=False,
        zhang_once_per_cell_v387=False))
    for u in (0,1):
        wp.to_torch(w.network.data['ledger_pos'])[0,u,u,70]=1
        wp.to_torch(w.network.data['ledger_gen'])[0,u,u,70]=1
    apply_zhang_reward_v288(w)
    assert float(w.buffers['v288_cognitive_bonus'].numpy()[0])==pytest.approx(28.8,abs=1e-3)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==1


def test_peer_retry_new_seq_does_not_get_second_information_bonus():
    net=_network()
    assert int(net.data['peer_novel_evidence_v364'].numpy()[0])==0
    for seq in (11,12,13):
        _arr(net,'now')[0]=1_000_000+seq*100_000
        _arr(net,'q_entries')[0,0,0]=1
        _arr(net,'q_expiry')[0,0,0]=_arr(net,'now')[0]+PKT_TTL_US
        _arr(net,'q_word0')[0,0,0,0]=(0&7)|(1<<3)|(5<<12)
        _arr(net,'q_word1')[0,0,0,0]=2
        wp.launch(_deliver_peer_v364,dim=1,inputs=[net.state,net.dims,seq],device='cpu')
    assert int(net.data['stats_peer'].numpy()[0])==3
    assert int(net.data['peer_novel_evidence_v364'].numpy()[0])==1
    assert int(net.data['ledger_pos'].numpy()[0,1,0,1])==2


def test_peer_fresh_independent_origin_is_credit_not_old_packet():
    net=_network()
    for seq,org,gen,pos in ((11,0,5,2),(12,0,6,2),(13,1,7,1)):
        _arr(net,'now')[0]=1_000_000+seq*100_000
        _arr(net,'q_entries')[0,0,0]=1
        _arr(net,'q_expiry')[0,0,0]=_arr(net,'now')[0]+PKT_TTL_US
        _arr(net,'q_word0')[0,0,0,0]=(org&7)|(1<<3)|(gen<<12)
        _arr(net,'q_word1')[0,0,0,0]=pos
        wp.launch(_deliver_peer_v364,dim=1,inputs=[net.state,net.dims,seq],device='cpu')
    assert int(net.data['stats_peer'].numpy()[0])==3
    assert int(net.data['peer_novel_evidence_v364'].numpy()[0])==2


def test_joint_reward_reports_novel_peer_not_packet_success():
    record=run_joint_radio_cpu_v345(envs=4,steps=10,seed=44,batch_size=8,
        learning_starts=2,updates_per_step=1,epsilon=.3,
        radio_idle_power_w=.2,radio_rx_power_w=.25)
    assert record['profile'].startswith('V364_')
    assert record['ds_fusion_mode']=='zhang_max'
    assert record['peer_packet_reward_disabled_v364'] is True
    assert record['gcs_packet_reward_disabled_v362'] is True
    assert record['gcs_novel_evidence']>0 and record['peer_novel_evidence']>0
    assert record['gcs_information_reward_total']==2.*record['gcs_novel_evidence']
    assert record['peer_information_reward_total']==.2*record['peer_novel_evidence']
    assert record['peer_delivered']>0 and record['training_updates']>0
    assert record['losses_finite'] and record['mac_overflow_worlds']==0


def test_unchanged_gcs_duplicate_packet_anti_spam_with_max_active():
    from tests.test_v362_gcs_novelty_antispam import (
        test_new_seq_old_evidence_does_not_mint_information_reward,
        test_same_original_evidence_through_different_radio_relay_is_not_new,
    )
    test_new_seq_old_evidence_does_not_mint_information_reward()
    test_same_original_evidence_through_different_radio_relay_is_not_new()


def test_fresh_sensor_revisit_is_new_measurement_not_packet_replay():
    # Zhang counts genuine new observations, so repeated sensing still adds
    # a count on every accepted sensor tick. MAX does not forbid this.
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dst=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    pwr=torch.full((1,6),.1)
    world.step_radio_power(xy,dst,pwr,pwr)
    n=world.network.data
    positive=n['ledger_pos'].numpy()[0,0,0].astype(np.int64)
    negative=n['ledger_neg'].numpy()[0,0,0].astype(np.int64)
    seen=np.flatnonzero(positive+negative)
    assert len(seen)>0
    cid=int(seen[0]);before=int(positive[cid]+negative[cid])
    world.step_radio_power(xy,dst,pwr,pwr)
    after=int(n['ledger_pos'].numpy()[0,0,0,cid])+int(n['ledger_neg'].numpy()[0,0,0,cid])
    assert after==before+1  # real sensor revisit, not cloned radio packet
    assert int(n['stats_gcs'].numpy()[0])==0


def test_gcs_new_origin_does_not_mint_information_reward_if_max_not_increased():
    # Two NEW independent origins, same 1-positive observation: Zhang Eq16
    # MAX remains 1. GCS accepts 2 fresh entries; reward should credit 1.
    from tests.test_v362_gcs_novelty_antispam import _deliver
    net=_network()
    _deliver(net,seq=11,entries=((0,1,5,1,0),),t=1_000_000)
    _deliver(net,seq=12,entries=((1,1,6,1,0),),t=1_200_000)
    assert int(net.data['stats_gcs'].numpy()[0])==2
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==2
    assert int(net.data['gcs_max_gain_v364'].numpy()[0])==1


def test_gcs_new_origin_below_existing_max_cannot_claim_reward():
    from tests.test_v362_gcs_novelty_antispam import _deliver
    net=_network()
    _deliver(net,seq=11,entries=((0,1,5,3,0),),t=1_000_000)
    _deliver(net,seq=12,entries=((1,1,6,1,0),),t=1_200_000)
    assert int(net.data['gcs_novel_evidence_v362'].numpy()[0])==2
    assert int(net.data['gcs_max_gain_v364'].numpy()[0])==3
    _deliver(net,seq=13,entries=((1,1,7,4,0),),t=1_400_000)
    assert int(net.data['gcs_max_gain_v364'].numpy()[0])==4


def test_peer_new_origin_below_existing_max_cannot_claim_reward():
    net=_network()
    for seq,org,gen,pos in ((11,0,5,3),(12,1,6,1),(13,1,7,4)):
        _arr(net,'now')[0]=1_000_000+seq*100_000
        _arr(net,'q_entries')[0,0,0]=1
        _arr(net,'q_expiry')[0,0,0]=_arr(net,'now')[0]+PKT_TTL_US
        _arr(net,'q_word0')[0,0,0,0]=(org&7)|(1<<3)|(gen<<12)
        _arr(net,'q_word1')[0,0,0,0]=pos
        wp.launch(_deliver_peer_v364,dim=1,inputs=[net.state,net.dims,seq],device='cpu')
    assert int(net.data['stats_peer'].numpy()[0])==3
    assert int(net.data['peer_novel_evidence_v364'].numpy()[0])==3
    assert int(net.data['peer_max_gain_v364'].numpy()[0])==4


def test_gcs_and_peer_max_counters_selective_reset():
    from tests.test_v362_gcs_novelty_antispam import _deliver
    net=_network(envs=2)
    _deliver(net,e=0,seq=11,entries=((0,1,5,2,0),))
    _deliver(net,e=1,seq=12,entries=((0,1,5,2,0),))
    assert net.data['gcs_max_gain_v364'].numpy().tolist()==[2,2]
    net.reset(np.array([1,0],dtype=np.uint8))
    assert net.data['gcs_max_gain_v364'].numpy().tolist()==[0,2]
    assert net.data['peer_max_gain_v364'].numpy().tolist()==[0,0]


def test_gcs_reward_telescopes_same_final_max_whether_sent_once_or_split():
    from tests.test_v362_gcs_novelty_antispam import _deliver
    bulk=_network();small=_network()
    _deliver(bulk,seq=11,entries=((0,1,7,3,0),))
    for seq,gen,count in ((11,5,1),(12,6,2),(13,7,3)):
        _deliver(small,seq=seq,entries=((0,1,gen,count,0),),t=1_000_000+seq*100_000)
    assert int(bulk.data['stats_gcs'].numpy()[0])==1
    assert int(small.data['stats_gcs'].numpy()[0])==3
    # Raw Zhang MAX rises from 0 to 3 regardless of number of packets.
    assert int(bulk.data['gcs_max_gain_v364'].numpy()[0])==3
    assert int(small.data['gcs_max_gain_v364'].numpy()[0])==3
    assert int(bulk.data['ledger_pos'].numpy()[0,2,0,1])==3
    assert int(small.data['ledger_pos'].numpy()[0,2,0,1])==3


def test_peer_reward_telescopes_same_final_max_whether_sent_once_or_split():
    def send(entries):
        net=_network()
        for seq,gen,count in entries:
            _arr(net,'now')[0]=1_000_000+seq*100_000
            _arr(net,'q_entries')[0,0,0]=1
            _arr(net,'q_expiry')[0,0,0]=_arr(net,'now')[0]+PKT_TTL_US
            _arr(net,'q_word0')[0,0,0,0]=(0&7)|(1<<3)|(gen<<12)
            _arr(net,'q_word1')[0,0,0,0]=count
            wp.launch(_deliver_peer_v364,dim=1,inputs=[net.state,net.dims,seq],device='cpu')
        return net
    bulk=send([(11,7,3)]);small=send([(11,5,1),(12,6,2),(13,7,3)])
    assert int(bulk.data['stats_peer'].numpy()[0])==1
    assert int(small.data['stats_peer'].numpy()[0])==3
    assert int(bulk.data['peer_max_gain_v364'].numpy()[0])==3
    assert int(small.data['peer_max_gain_v364'].numpy()[0])==3


def test_max_positive_and_negative_are_independent_before_ds_mass():
    # Zhang Eq.(16) computes separate positive/negative MAX, even when
    # each MAX comes from a different original UAV.
    import math
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=False)
    d=world.network.data
    cid=97
    for origin,pos,neg in ((0,3,1),(1,2,4)):
        wp.to_torch(d['ledger_pos'])[0,6,origin,cid]=pos
        wp.to_torch(d['ledger_neg'])[0,6,origin,cid]=neg
        wp.to_torch(d['ledger_gen'])[0,6,origin,cid]=9
    out=wp.zeros((1,3),dtype=wp.float32,device='cpu')
    wp.launch(_probe_gcs_v364,dim=1,inputs=[world.network.state,world.network.dims,cid,out],device='cpu')
    a=(1-.8)**3
    b=(1-.8)**4
    d=a+b-a*b
    independent=np.array([(1-a)*b/d,(1-b)*a/d,a*b/d],dtype=np.float32)
    np.testing.assert_allclose(out.numpy()[0],independent,rtol=1.e-5,atol=1.e-6)


def test_gcs_max_counter_stale_version_has_no_new_bonus():
    from tests.test_v362_gcs_novelty_antispam import _deliver
    net=_network()
    _deliver(net,seq=11,entries=((0,1,9,3,0),),t=1_000_000)
    _deliver(net,seq=12,entries=((0,1,8,2,0),),t=1_200_000)
    _deliver(net,seq=13,entries=((0,1,9,3,0),),t=1_300_000)
    assert int(net.data['gcs_max_gain_v364'].numpy()[0])==3
    assert int(net.data['stats_gcs'].numpy()[0])==3
    assert int(net.data['ledger_pos'].numpy()[0,2,0,1])==3


@wp.kernel
def _deliver_peer_e_v364(s:NetworkBuffersV67,d:SimDimsV67,e:int,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),d,e,1,0,0,0,seq)


def test_peer_max_gain_really_resets_only_selected_world():
    net=_network(envs=2)
    for e in (0,1):
        _arr(net,'now')[e]=1_000_000
        _arr(net,'q_entries')[e,0,0]=1
        _arr(net,'q_expiry')[e,0,0]=1_000_000+PKT_TTL_US
        _arr(net,'q_word0')[e,0,0,0]=(0&7)|(1<<3)|(5<<12)
        _arr(net,'q_word1')[e,0,0,0]=2
        wp.launch(_deliver_peer_e_v364,dim=1,inputs=[net.state,net.dims,e,11+e],device='cpu')
    assert net.data['peer_max_gain_v364'].numpy().tolist()==[2,2]
    net.reset(np.array([1,0],dtype=np.uint8))
    assert net.data['peer_max_gain_v364'].numpy().tolist()==[0,2]


def test_peer_exact_packet_duplicate_is_reacked_without_extra_bonus():
    net=_network()
    for repeat in range(2):
        _arr(net,'now')[0]=1_000_000+repeat*100_000
        _arr(net,'q_entries')[0,0,0]=1
        _arr(net,'q_expiry')[0,0,0]=1_000_000+PKT_TTL_US
        _arr(net,'q_word0')[0,0,0,0]=(0&7)|(1<<3)|(5<<12)
        _arr(net,'q_word1')[0,0,0,0]=2
        wp.launch(_deliver_peer_v364,dim=1,inputs=[net.state,net.dims,11],device='cpu')
    assert int(net.data['stats_peer'].numpy()[0])==1
    assert int(net.data['peer_max_gain_v364'].numpy()[0])==2
    assert int(net.data['q_count'].numpy()[0,1])==2  # retry still ACKed


def test_max_mode_is_rejected_for_decaying_nonraw_evidence_or_nonboolean_flag():
    from dataclasses import replace
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    base=make_world_params(envs=1,steps=12,seed=44)
    with pytest.raises(ValueError,match='static_raw_count'):
        replace(base,zhang_max_fusion_v364=True,static_raw_count=False).validate()
    # V395 explicitly ALLOWS Zhang-MAX raw counts with Xue upload-time AoI discount.
    replace(base,zhang_max_fusion_v364=True,static_raw_count=True,ds_aoi_eta=.02).validate()
    with pytest.raises(ValueError,match='strictly bool'):
        make_radio_energy_world_v345(envs=1,seed=44,zhang_max_fusion_v364=1)
