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


# V362 regression: GCS recipient accepts a resent packet but reward must
# credit only genuinely new (origin,cell,generation,count) evidence, not seq/PDR.
from tests import test_v362_gcs_novelty_antispam as anti_spam


def test_gcs_duplicate_new_seq_packet_keeps_novelty_zero_after_first():
    anti_spam.test_new_seq_old_evidence_does_not_mint_information_reward()


def test_gcs_new_generation_without_new_counts_does_not_mint_reward():
    anti_spam.test_newer_generation_without_new_sensor_count_gives_zero_new_credit()


def test_gcs_multisource_mixed_packet_new_and_old_information():
    anti_spam.test_mixed_duplicate_and_independent_entries_only_credits_new()


def test_gcs_reward_pilot_real_actor_uses_only_new_evidence_not_pdr():
    anti_spam.test_real_joint_actor_world_reports_gcs_novelty_separately_from_pdr()


def test_gcs_different_relay_same_origin_evidence_is_not_new():
    anti_spam.test_same_original_evidence_through_different_radio_relay_is_not_new()


# V364 production: information reward follows the Zhang MAX count increases
# at GCS/peer, never raw network packet count or fixed per-entry bonuses.
from tests import test_v364_zhang_max_production_antispam as max_anti


def test_v364_gcs_new_origin_below_max_never_mints_bonus():
    max_anti.test_gcs_new_origin_below_existing_max_cannot_claim_reward()


def test_v364_peer_same_packet_three_sequences_one_accepted_record():
    max_anti.test_peer_retry_new_seq_does_not_get_second_information_bonus()


def test_v364_peer_new_origin_below_max_never_mints_bonus():
    max_anti.test_peer_new_origin_below_existing_max_cannot_claim_reward()


def test_v364_gcs_split_packet_reward_same_as_single_latest_snapshot():
    max_anti.test_gcs_reward_telescopes_same_final_max_whether_sent_once_or_split()


def test_v364_peer_split_packet_reward_same_as_single_latest_snapshot():
    max_anti.test_peer_reward_telescopes_same_final_max_whether_sent_once_or_split()


def test_v364_max_gain_counters_selectively_reset():
    max_anti.test_gcs_and_peer_max_counters_selective_reset()


def test_v364_peer_exact_duplicate_is_reacked_without_bonus():
    max_anti.test_peer_exact_packet_duplicate_is_reacked_without_extra_bonus()


def test_v364_stale_gcs_generation_never_mints_bonus():
    max_anti.test_gcs_max_counter_stale_version_has_no_new_bonus()


def test_v364_peer_selective_reset_preserves_other_world_count():
    max_anti.test_peer_max_gain_really_resets_only_selected_world()
