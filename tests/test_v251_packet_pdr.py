from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67, _qpush_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251, pdr_receive_v251
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, PKT_DATA, PKT_TTL_US, SimDimsV67


@wp.kernel
def _emulate_copy_and_receptions(s: NetworkBuffersV67, dims: SimDimsV67, mode: int):
    src = 0
    gcs = dims.gcs_id
    seq = s.q_seq[0, src, 0]
    expiry = s.q_expiry[0, src, 0]
    if mode == 0:
        # Relay preserves original source, sequence and expiry. The later
        # original-hop replay is not a second distinct application arrival.
        relay = 1
        slot = _qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next), dims, 0, relay, PKT_DATA, 100, src, gcs, seq, expiry, wp.uint32(3), 1, 1)
        _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next), dims, 0, gcs, relay, slot, src, seq)
        _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next), dims, 0, gcs, src, 0, src, seq)
    elif mode == 1:
        s.now[0] = PKT_TTL_US
        _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next), dims, 0, gcs, src, 0, src, seq)


def _network_and_offers():
    network = WarpCompressedRadioNetworkV67(1, num_uavs=4, grid_w=2, q_cap=1)
    network.dims.enable_pdr_audit = 1
    data = network.data
    ledger = data["ledger_gen"].numpy()
    for u in range(3):
        ledger[0, u, u, 0] = 0
    wp.copy(data["ledger_gen"], wp.array(ledger, dtype=wp.int16, device="cpu"))
    # Source 2 has a full queue; its GCS offer is generated but rejected.
    q_count = wp.array(np.array([[0, 0, 1, 0, 0]], dtype=np.uint8), dtype=wp.uint8, device="cpu")
    wp.copy(data["q_count"], q_count)
    # src0→GCS, src1 silent (unused relay slot), src2→GCS, src3 silent.
    dest = wp.array(np.array([[4, -1, 4, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
    wp.launch(inject_v67, dim=(1, 4), inputs=[network.state, network.dims, dest], device="cpu")
    return network


@pytest.mark.parametrize("mode, received", [(0, 1), (1, 0)])
def test_pdr_counts_queued_and_rejected_offers_and_dedups_relay_and_retry(mode, received):
    net = _network_and_offers()
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [2]
    assert net.data["stats_drop"].numpy().tolist() == [1]
    wp.launch(_emulate_copy_and_receptions, dim=1, inputs=[net.state, net.dims, mode], device="cpu")
    assert net.data["pdr_gcs_received"].numpy().tolist() == [received]
    assert not net.data["pdr_invalid"].numpy().any()
    net.reset()
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [0]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [0]


def test_peer_destination_does_not_enter_gcs_data_cohort():
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=1)
    net.dims.enable_pdr_audit = 1
    ledger = net.data["ledger_gen"].numpy()
    ledger[0, 0, 0, 0] = 0
    wp.copy(net.data["ledger_gen"], wp.array(ledger, dtype=wp.int16, device="cpu"))
    dest = wp.array(np.array([[1, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
    wp.launch(inject_v67, dim=(1, 2), inputs=[net.state, net.dims, dest], device="cpu")
    assert net.data["q_count"].numpy().tolist() == [[1, 0, 0]]
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [0]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [0]


@wp.kernel
def _test_ring(s: NetworkBuffersV67, delivered: int):
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, 0, 1, PKT_TTL_US)
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, 0, 2, PKT_TTL_US + 11_000_000)
    s.now[0] = 11_000_000
    # Late old arrival must not match or invalidate after its TTL.
    pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, 0, 1, PKT_TTL_US)
    if delivered != 0:
        pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, 0, 2, PKT_TTL_US + 11_000_000)
    # Unsupported same-source burst aliases a still-live reservation.
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, 0, 3, PKT_TTL_US + 11_500_000)


@pytest.mark.parametrize("delivered", [False, True])
def test_ring_reuse_after_ttl_and_live_bucket_alias_invalidation(delivered):
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=1)
    wp.launch(_test_ring, dim=1, inputs=[net.state, int(delivered)], device="cpu")
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [3]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [int(delivered)]
    assert net.data["pdr_invalid"].numpy().tolist() == [[int(not delivered), 0]]
