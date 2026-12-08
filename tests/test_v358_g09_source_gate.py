"""G09 source-gated CPU energy accounting: original + new independent oracle.

Includes randomized actual-Warp MAC+motion battery conservation, calibrated
RX energy and preflight, Kahan HELLO/DATA extra energy and partial-window abort.
Fresh full-flow after this file is run by close_gate_v353.py, not mocked here.
"""
from tests import test_v358_g09_energy_conservation as conservation
from tests import test_v345_radio_listening_energy as rx
from tests import test_v343_data_power_frame as data
from tests import test_v337_tx_packet_power_audit as hello
from tests import test_v252_motion_energy_reset as retirement


def test_independent_live_zeng_25mw_hello_500mw_data():
    conservation.test_independent_zeng_pa_idle_rx_energy_conservation_live_world(.025,.5,False)


def test_independent_live_zeng_500mw_hello_25mw_data_with_rx():
    conservation.test_independent_zeng_pa_idle_rx_energy_conservation_live_world(.5,.025,True)


def test_independent_live_zeng_both_100mw_with_rx():
    conservation.test_independent_zeng_pa_idle_rx_energy_conservation_live_world(.1,.1,True)


def test_independent_live_zeng_both_500mw_with_rx():
    conservation.test_independent_zeng_pa_idle_rx_energy_conservation_live_world(.5,.5,True)


def test_battery_insolvency_preflight_mutes_and_disables_sensing():
    conservation.test_battery_floor_and_no_radio_for_fully_retired_low_budget_uav()


def test_rx_12w_requires_more_than_tx_only_conservative_reserve():
    conservation.test_supported_high_rx_idle_power_requires_complete_tick_preflight_reserve()


def test_low_radio_profiles_preserve_exact_original_reserve():
    for enabled,idle,power in ((False,0.,0.),(True,0.,0.),(True,.2,.25),(True,1.,3.)):
        conservation.test_rx_below_max_tx_does_not_change_conservative_reserve(enabled,idle,power)


def test_real_rx_charge_even_when_app_is_silent():
    rx.test_explicit_nonzero_idle_power_burns_energy_even_without_data()


def test_received_packet_rx_time_requires_successful_phy_decode():
    rx.test_receive_activity_is_based_on_successful_phy_frame_decode_only()


def test_zero_profile_is_exact_noop_network_and_world():
    rx.test_radio_listening_zero_profile_remains_cpu_parity_with_v344()


def test_reject_unphysical_radio_hardware_profile():
    rx.test_radio_listen_profile_rejects_unphysical_parameters_before_world()


def test_real_data_frame_power_corrects_joules_25_100_500mw():
    data.test_data_power_25_100_500mw_is_applied_to_real_data_frames_only()


def test_hello_energy_500mw_increment_exact_under_float32_kahan():
    hello.test_battery_extra_hello_energy_is_accounted_with_kahan_precision()


def test_energy_reserve_is_bound_not_actual_energy_subtraction():
    retirement.test_energy_reserve_does_not_replace_actual_debit()


def test_warp_no_motion_or_tx_below_battery_reserve():
    retirement.test_warp_insolvent_uav_cannot_move_transmit_or_sense_and_remains_an_obstacle()


def test_mac_overflow_aborts_battery_commit():
    retirement.test_warp_energy_preflight_does_not_commit_battery_on_mac_overflow()
