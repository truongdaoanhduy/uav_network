"""G10 curated runtime Actor 95D anti-oracle / mask / power / MATD3 gate.

True world, decode-cache, source oracle tainting, and replay validations. A
separate fresh end-to-end V353 run is MANDATORY via close_gate_v353.py.
"""
from tests import test_v359_g10_actor95_privacy as privacy
from tests import test_v347_fullflow_audit as source347
from tests import test_v339_network_peer_obs as source339
from tests import test_v341_explicit_recipient_mask as source341
from tests import test_v344_joint_hello_data_power as source344
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def test_actor_95_dim_abi_is_private_local_observation():
    privacy.test_95d_field_offsets_earliest_known_local_sensor_and_action_mask()


def test_observer_rejects_truth_private_ledger_without_network_packet():
    privacy.test_peer_truth_and_private_other_uav_ds_cannot_change_observer0_without_packet()


def test_peer_hello_future_or_expired_never_exposes_recipient():
    privacy.test_receiver_local_hello_timestamp_future_or_expired_never_unmasks_peer()


def test_peer_slots_remain_sender_id_stable():
    privacy.test_hello_fields_indexed_by_real_recipient_id_in_95d_not_nearest()


def test_local_last_hello_data_powers_do_not_change_mask():
    privacy.test_local_power_history_has_independent_hello_data_and_does_not_modify_mask()


def test_real_exploring_and_deterministic_actor_obey_mask():
    privacy.test_actor_deterministic_and_exploratory_paths_follow_actual_95d_mask()


def test_raw_pooled_500d_is_not_observation_oracle():
    privacy.test_poisoning_unused_500d_raw_pooled_map_never_changes_95d_policy_input()


def test_native_cell_ds_change_is_receiver_private():
    privacy.test_private_ds_mass_changes_only_own_native_cell_observation()


def test_v347_sender_id_slots_sorted_by_id_not_distance():
    source347.test_decoded_hello_slots_are_recipient_id_stable_not_nearest_first()


def test_v347_private_receiver_hello_ttl():
    source347.test_v347_neighbor_identity_cache_stays_private_and_expires()


def test_v347_actor_replay_xy_norm_same_as_executed():
    source347.test_real_executed_force_equals_replay_and_target_force(HybridMATD3V344,95)


def test_hello110_cache_only_updates_on_phy_decode():
    source339.test_unreceived_peer_truth_mutation_cannot_update_anothers_actor()


def test_no_received_hello_never_reveals_close_peer():
    source339.test_close_peer_without_decoded_hello_is_not_visible()


def test_v341_mask_requires_hello_route_dirty_but_silent_legal():
    source341.test_eight_way_mask_contains_only_received_alive_routes_and_dirty()


def test_v341_forced_no_hello_peer_cannot_inject_data():
    source341.test_no_hello_rx_no_uav_app_target_even_if_route_exists()


def test_v344_model_rejects_self_or_unseen_recipient():
    source344.test_destination_self_and_unknown_never_selected_even_exploring()


def test_v344_replay_refuses_forbidden_recipient():
    source344.test_v344_replay_rejects_disallowed_peer_without_mask_bypass()


def test_v344_actor_gradient_updates_xy_hello_data_and_recipient_logits():
    source344.test_v344_discrete_recipient_head_receives_real_policy_gradient()


from tests import test_v364_zhang_max_production_antispam as max_anti


def test_v364_actor_native_f_u_95d_uses_max_and_preserves_receiver_privacy():
    max_anti.test_belief_max_for_actor_and_gcs_not_sum_2_origins()
