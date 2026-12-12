"""Z3-C04: source-local unsent DATA eviction is a loss, not a reset censor.

Exercises the real bounded Warp packet FIFO, cohort register and reset kernels.
"""
import numpy as np
import warp as wp

from zhang_xue.gpu.kernels.mac_storage_v383 import _qpush_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251, pdr_receive_v251
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, PKT_DATA, PKT_E2E_ACK, PKT_TTL_US,
)


@wp.kernel
def _evict_with_ack(s: NetworkBuffersV67, d: SimDimsV67,
                    relay: int, attempted_tail: int, delivered_first: int):
    e = wp.tid()
    s.now[e] = 1_000_000
    tx = relay  # Either the original source 0 or relay 1.
    expiry = s.now[e] + PKT_TTL_US
    first = _qpush_v67(s,d,e,tx,PKT_DATA,101,0,d.gcs_id,101,expiry,wp.uint32(1),0,1)
    second = _qpush_v67(s,d,e,tx,PKT_DATA,102,0,d.gcs_id,102,expiry,wp.uint32(1),0,1)
    if first >= 0 and second >= 0:
        pdr_offer_v251(s,e,0,101,expiry)
        pdr_offer_v251(s,e,0,102,expiry)
        if attempted_tail != 0:
            s.q_upstream_ttl[e,tx,second]=wp.uint16(1)
        if delivered_first != 0:
            pdr_receive_v251(s,e,0,101,expiry)
        if relay == 0:
            s.pending_valid[e,0,0] = wp.uint8(1)
            s.pending_seq[e,0,0] = 102
            s.pending_dst[e,0,0] = wp.int8(d.gcs_id)
            s.pending_expiry[e,0,0] = expiry
            s.pending_entries[e,0,0] = wp.uint8(1)
        _qpush_v67(s,d,e,tx,PKT_E2E_ACK,103,1,0,103,expiry,wp.uint32(1),0,0)


def _run(relay=0, attempted_tail=0, delivered_first=0):
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,
        enable_peer_telemetry=True,pdr_cohort_v308_optin=True,
    )
    n.dims.enable_pdr_audit=1
    wp.launch(_evict_with_ack,dim=1,inputs=[n.state,n.dims,
            relay,attempted_tail,delivered_first],device='cpu')
    prior={k:n.data[k].numpy().copy() for k in (
        'pdr_seq_v308','pdr_expiry_v308','pdr_gcs_offered','pdr_gcs_received',
        'stats_drop','pending_valid')}
    n.reset(np.array([True],dtype=bool))
    after={k:int(n.data[k].numpy()[0]) for k in (
        'v313_censored_unreceived_at_reset','v313_gcs_offered_total',
        'v313_gcs_received_total','v313_completed_episodes','v313_invalid_episodes')}
    return prior,after


def test_source_owned_never_transmitted_eviction_is_loss_not_censored():
    prior,after=_run()
    assert prior['stats_drop'][0]==1
    assert prior['pending_valid'][0,0,0]==0  # Original pending-watermark fix preserved.
    assert after['v313_gcs_offered_total']==2  # Never silently shrink denominator.
    assert after['v313_gcs_received_total']==0
    assert after['v313_completed_episodes']==1
    assert after['v313_invalid_episodes']==0
    assert after['v313_censored_unreceived_at_reset']==1  # One live packet remains.


def test_relay_eviction_preserves_potential_inflight_source_censor():
    prior,after=_run(relay=1)
    assert prior['stats_drop'][0]==1
    assert after['v313_gcs_offered_total']==2
    assert after['v313_censored_unreceived_at_reset']==2


def test_previously_attempted_source_packet_is_not_assumed_unsent():
    prior,after=_run(attempted_tail=1)
    assert prior['stats_drop'][0]==1
    assert after['v313_censored_unreceived_at_reset']==2


def test_successful_gcs_receipt_not_recounted_as_loss_or_censor():
    prior,after=_run(delivered_first=1)
    assert prior['pdr_gcs_received'][0]==1
    assert after['v313_gcs_received_total']==1
    assert after['v313_gcs_offered_total']==2
    assert after['v313_censored_unreceived_at_reset']==0
