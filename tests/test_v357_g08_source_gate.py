"""G08 closure: actual joint-radio V345 physics/sensing/Zhang reward contracts.

Keep assertions in the original dedicated tests; select focused executions.
V353 closure adds a NEW reset->actor->network->DS->reward->replay full-flow.
"""
from tests import test_v357_g08_zhang_reward_v345 as actual
from tests import test_v346_zhang_diagonal_motion as force
from tests import test_v284_zhang_penalty_no_shield as penalty
from tests import test_v288_zhang_reward_alignment as reward
from tests import test_v287_zhang_eq26_footprint as footprint


def test_actual_hybrid_radio_world_receives_eq27_cognitive_reward():
    actual.test_joint_radio_step_uses_local_ds_information_gain_not_only_gcs_bonus()


def test_actual_world_has_identical_once_only_reward_on_two_call_paths():
    actual.test_direct_step_and_radio_power_step_reward_identical_no_double_counting()


def test_eq28_upcross_0p95_without_truth_or_gcs():
    actual.test_eq28_remote_cell_crosses_95_percent_once_without_gcs_or_truth_oracle()


def test_selective_reset_reinitializes_only_one_reward_history():
    actual.test_selective_reset_clears_only_selected_world_eq27_history()


def test_sensing_footprint_100m_matches_cell_center_geometry():
    actual.test_sensor_100m_footprint_cell_centers_exact_independent_oracle()


def test_force_45deg_one_disk_budget_executes_on_real_world():
    force.test_full_v345_diagonal_45deg_uses_one_vector_acceleration_budget()


def test_zero_force_coast_and_inverse_braking():
    force.test_zero_force_coasts_then_opposite_diagonal_force_brakes()


def test_oblique_speed_cap_uses_vector_norm():
    force.test_full_v345_oblique_action_is_continuous_and_speed_clipped_by_norm()


def test_no_grid_eight_way_and_no_shield_intervention():
    force.test_zhang_diagonal_is_not_grid_eight_way_and_no_shield_intervention()


def test_collisions_are_reward_penalties_not_termination():
    penalty.test_all_three_zhang_penalties_no_shield_or_collision_termination('cpu')


def test_exact_force_movement_even_at_unsafe_collision():
    penalty.test_no_shield_executes_force_exactly_even_at_collision('cpu')


def test_z_v288_eq27_cognitive_delta_and_eq28_single_threshold_crossing():
    reward.test_threshold_crossing_uncertainty_difference_and_no_repeated_bonus('cpu')


def test_z_v288_reward_can_be_negative_and_recrossing():
    reward.test_negative_cognitive_delta_and_recrossing('cpu')


def test_z_v288_eq27_eq28_independent_numeric_ds_oracle():
    reward.test_reward_sum_component_abi_and_oracle_formula('cpu')


def test_z_v288_reward_selective_reset_preserves_other_world():
    reward.test_selective_reset_clears_prev_belief_bonus_but_preserves_other_world('cpu')


def test_obstacle_fov_matches_independent_numpy_oracle():
    footprint.test_randomized_gpu_kernel_matches_independent_numpy_geometry_oracle('cpu')
