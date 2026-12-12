"""G11 selected MATD3 policy/critic/replay CPU audit; real fresh fullflow via V353."""
from tests import test_v360_g11_matd3_oracles as g11
from tests import test_v344_joint_hello_data_power as v344
from tests import test_v347_fullflow_audit as v347
from uav_network.algorithms.baselines.hybrid_matd3_v344 import HybridMATD3V344


def test_independent_bellman_twin_critic_terminal_bootstrap():
    g11.test_twin_critic_clipped_double_q_matches_exact_independent_bellman_oracle()


def test_policy_delay_and_target_polyak_exact():
    g11.test_actor_and_target_freeze_on_first_step_then_update_only_on_second()


def test_noise_only_continuous_and_recipient_mask_untouched():
    g11.test_target_policy_noise_only_4_continuous_not_categorical_or_self_mask()


def test_actor_depleted_no_adam_drift():
    g11.test_exhausted_actor_has_zero_executed_actions_and_skips_adam_step()


def test_data_power_tanh_diagnostics_exist_and_finite():
    g11.test_actor_update_reports_data_power_tanh_saturation_alongside_hello_and_motion()


def test_data_power_tanh_reports_pinned_saturation_100_percent():
    g11.test_data_tanh_saturation_diagnostic_detects_pinned_power_head()


def test_actual_network_actor_pilot_reports_data_tanh_and_pre_tanh():
    g11.test_real_v358_matd3_cpu_pilot_exposes_data_saturation_in_last_loss()


def test_critic_target_double_q_and_gumbel_update_v344():
    v344.test_hybrid_ctde_twins_training_gumbel_masked_gradient_and_smoothing()


def test_gradient_received_by_continuous_and_8recipient_head():
    v344.test_v344_discrete_recipient_head_receives_real_policy_gradient()


def test_invalid_replay_categorical_action_is_rejected():
    v344.test_v344_replay_rejects_disallowed_peer_without_mask_bypass()


def test_model_actor_exploration_cannot_choose_self_or_unseen():
    v344.test_destination_self_and_unknown_never_selected_even_exploring()


def test_replay_execution_2d_force_projection_matches_critic():
    v347.test_real_executed_force_equals_replay_and_target_force(HybridMATD3V344,95)


def test_replay_rejects_nonexecuted_outside_disk_action():
    v347.test_v347_replay_cannot_store_uncalibrated_xy_execution()


from tests import test_v364_zhang_max_production_antispam as max_anti


def test_v364_hybrid_runner_reports_max_reward_and_no_packet_bonuses():
    max_anti.test_joint_reward_reports_novel_peer_not_packet_success()
