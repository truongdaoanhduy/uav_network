"""G07 narrowly scoped closure regressions across actual packet-backed worlds.

Every test uses the *real* Warp network/app machinery, no mocked delivery.
The fresh reset-to-training whole-flow test is added by close_gate_v353.py.
"""
import pytest

from tests import test_v340_peer_ds_mule as peer
from tests import test_v305_gpu_ack_e2e as e2e
from tests import test_v305_e2e_window as window
from tests import test_v326_e2e_ack_custody_stats as custody
from tests.test_v356_g07_ack_expiry import test_ack_at_or_after_expired_snapshot_is_not_live as _ack_ttl_boundaries
from tests.test_v356_g07_gcs_aoi import test_multisource_out_of_order_older_gen_does_not_refresh_gcs_latest_age as _aoi_pair


def test_real_peer_then_data_mule_forwards_origin0_to_gcs():
    peer.test_v340_peer_then_mule_moves_original_uav0_evidence_without_uav0_gcs_send()


def test_peer_origin_generation_not_double_counted():
    peer.test_v340_peer_evidence_not_double_counted_and_hello_is_local()


def test_peer_decision_does_not_use_global_position_oracle():
    peer.test_v340_fails_closed_if_route_selection_or_network_telemetry_is_oracle()


def test_real_gcs_data_ack_sets_exact_watermark():
    e2e.test_real_packed_data_gcs_and_delayed_e2e_ack('cpu')


def test_lost_ack_duplicate_reception_is_idempotent():
    e2e.test_gcs_duplicate_data_after_lost_e2e_ack_is_idempotent('cpu')


def test_wrong_source_invalid_seq_and_repeat_ack_fail_closed():
    custody.test_unmatched_wrong_destination_and_duplicate_ack_are_not_success('cpu')


@pytest.mark.parametrize('window_size',(1,2,4))
def test_multiple_inflight_reverse_ack_updates_original_snapshots(window_size):
    window.test_multiple_outstanding_distinct_snapshots_and_reverse_ack('cpu',window_size)


@pytest.mark.parametrize('offset,accept', [(-1,True),(0,False),(1,False)])
def test_expired_ack_boundary(offset,accept):
    _ack_ttl_boundaries(offset,accept)


def test_gcs_generation_age_pair_never_regresses_on_old_evidence():
    _aoi_pair()
