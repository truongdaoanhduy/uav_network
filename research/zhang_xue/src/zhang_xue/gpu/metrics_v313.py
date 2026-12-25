"""UavNetSim-style GCS delivery accounting for a canonical DSDV research mission.

Original source: UavNetSim simulator/metrics.py (PDR and packet E2E delay).
The unique DS DATA payload and endpoint GCS are *project extensions*.

Completed episodes are aggregated on training resets by reset_v67. An
independent held-out evaluator does not reset terminal worlds, so it passes
the exact terminal world mask here, which folds their *current* counters into
the report without mutating the radio state or double-counting.
"""
from __future__ import annotations

import numpy as np

from .state_v67 import DSDV_CTRL_CAP


def read_production_metrics(net, *, terminal_worlds=None) -> dict:
    if net.routing_profile != 'dsdv' or net.dims.route_mode != 2:
        raise ValueError('Canonical production metrics require UavNetSim DSDV')
    return _read_production_gcs_metrics_common_v381(net,terminal_worlds=terminal_worlds)


def read_neighbor82_production_metrics_v381(net, *, terminal_worlds=None) -> dict:
    if net.routing_profile != 'neighbor82' or net.dims.route_mode != 2:
        raise ValueError('Neighbor82 production metrics require direct-neighbor routing_profile=neighbor82')
    result = _read_production_gcs_metrics_common_v381(net,terminal_worlds=terminal_worlds)
    result['contract'] = 'V381_NEIGHBOR82_ACTOR_SELECTED_GCS_PACKET_METRICS'
    result['source'] = 'Neighbor82 actor-selected hops and real GCS DATA/ACK counters (not UavNetSim DSDV parity)'
    result['routing_profile'] = 'neighbor82'
    # These counters are storage inherited from DSDV's shared HELLO FIFO.
    # Do not present legacy field names as DSDV trigger traffic for Neighbor82.
    for key in list(result):
        if key.startswith('active_dsdv_'):
            result['legacy_storage_' + key[len('active_dsdv_'):]] = result.pop(key)
    result['pdr_limitations'] = ('Neighbor82 sends DATA only via explicitly selected '
        'next hop; requested/admitted/offered/received are different denominators. '
        'Original DSDV source equivalence is NOT claimed. ' + result['pdr_limitations'])
    return result


def _read_production_gcs_metrics_common_v381(net, *, terminal_worlds=None) -> dict:
    if (net.dims.enable_pdr_audit != 1 or
            np.any(net.data['pdr_cohort_v308_enabled'].numpy() != 1)):
        raise RuntimeError('PDR event tracking is not enabled for all worlds')

    def get(name):
        return net.data[name].numpy().astype(np.int64).reshape(-1)

    historical_requested = get('v329_gcs_requested_total')
    historical_admitted = get('v329_gcs_admitted_total')
    historical_offered = get('v313_gcs_offered_total')
    historical_received = get('v313_gcs_received_total')
    historical_arrivals = get('v313_gcs_arrivals_total') if 'v313_gcs_arrivals_total' in net.data else historical_received
    historical_delay = get('v313_gcs_delays_total_us')
    historical_bits = get('v313_gcs_bits_total')
    historical_hops = get('v313_gcs_hops_total')
    historical_hello = get('v313_hello_generated_total')
    episodes = get('v313_completed_episodes')
    historical_invalid = get('v313_invalid_episodes')
    censored_on_reset = get('v313_censored_unreceived_at_reset')

    current_requested = get('pdr_gcs_requested')
    current_admitted = get('pdr_gcs_admitted')
    current_offered = get('pdr_gcs_offered')
    current_received = get('pdr_gcs_received')
    current_arrivals = get('stats_gcs') if 'stats_gcs' in net.data else current_received
    current_delay = get('stats_gcs_delivery_delay_us_v312')
    current_bits = get('stats_gcs_delivery_bits_v312')
    current_hops = get('stats_gcs_hops_v312')
    current_hello = get('stats_control_generated_v312')
    triggered_generated = get('dsdv_trigger_generated')
    triggered_received = get('dsdv_trigger_rx')
    triggered_rebroadcast = get('dsdv_trigger_rebroadcast')
    control_enqueued = get('dsdv_control_enqueued')
    control_lost = get('dsdv_control_lost')
    control_backlog = net.data['dsdv_ctrl_count'].numpy().astype(np.int64)
    # Neighbor82 reports bounded HELLO loss as a metric, NOT DSDV source-parity failure.
    if np.any(control_lost > 0) and net.routing_profile == 'dsdv':
        raise RuntimeError('Bounded Warp DSDV control FIFO dropped packet(s); source parity INVALID')
    current_invalid = np.any(net.data['pdr_invalid'].numpy() != 0, axis=1)
    current_seq = net.data['pdr_seq_v308'].numpy().astype(np.int32)
    current_expiry = net.data['pdr_expiry_v308'].numpy().astype(np.int64)
    current_time = get('now')
    current_outstanding = np.logical_and(
        current_seq > 0, current_expiry > current_time[:, None, None],
    ).sum(axis=(1, 2)).astype(np.int64)

    if getattr(net.dims,'neighbor82_v377',0)!=0:
        from .gcs_packet_liveness_v414 import live_gcs_counts_v414
        current_outstanding=live_gcs_counts_v414(net).numpy().astype(np.int64)

    if terminal_worlds is None:
        terminal = np.zeros(len(episodes), dtype=bool)
    else:
        terminal = np.asarray(terminal_worlds)
        if terminal.shape != (len(episodes),) or terminal.dtype != np.dtype(bool):
            raise ValueError('terminal_worlds must be the exact boolean held-out world mask')
        terminal = terminal.copy()
    active = ~terminal
    completed_invalid = int(historical_invalid.sum() + current_invalid[terminal].sum())
    all_invalid = completed_invalid + int(current_invalid[active].sum())

    complete_req = int(historical_requested.sum() + current_requested[terminal].sum())
    complete_admit = int(historical_admitted.sum() + current_admitted[terminal].sum())
    complete_off = int(historical_offered.sum() + current_offered[terminal].sum())
    complete_rx = int(historical_received.sum() + current_received[terminal].sum())
    complete_arrivals = int(historical_arrivals.sum() + current_arrivals[terminal].sum())
    complete_delay = int(historical_delay.sum() + current_delay[terminal].sum())
    complete_bits = int(historical_bits.sum() + current_bits[terminal].sum())
    complete_hops = int(historical_hops.sum() + current_hops[terminal].sum())
    complete_hello = int(historical_hello.sum() + current_hello[terminal].sum())
    complete_censored = int(censored_on_reset.sum() + current_outstanding[terminal].sum())

    overall_off = int(historical_offered.sum() + current_offered.sum())
    overall_rx = int(historical_received.sum() + current_received.sum())
    if complete_rx > complete_off or overall_rx > overall_off:
        raise RuntimeError('V313 counted more unique GCS DATA deliveries than offers')
    if np.any(episodes < 0) or np.any(historical_invalid > episodes):
        raise RuntimeError('V313 completed-episode bookkeeping corrupted')
    if complete_censored > complete_off - complete_rx:
        raise RuntimeError('V313 censored packets exceed undelivered packets')

    return {
        'contract': 'V313_ONE_DSDV_A2A_GCS_PACKET_METRICS',
        'source': 'UavNetSim simulator/metrics.py: PDR + packet E2E delay; project GCS DS accounting',
        'world_count': len(current_offered),
        'all_at_stop_control_enqueued':int((get('v383_control_enqueued_total')+get('dsdv_control_enqueued')).sum()),
        'all_at_stop_control_fifo_lost':int((get('v383_control_lost_total')+get('dsdv_control_lost')).sum()),
        'all_at_stop_trigger_generated':int((get('v383_trigger_generated_total')+get('dsdv_trigger_generated')).sum()),
        'all_at_stop_trigger_rx':int((get('v383_trigger_rx_total')+get('dsdv_trigger_rx')).sum()),
        'all_at_stop_trigger_rebroadcast':int((get('v383_trigger_rebroadcast_total')+get('dsdv_trigger_rebroadcast')).sum()),
        'completed_episodes_count': int(episodes.sum() + terminal.sum()),
        'explicitly_finalized_heldout_worlds': int(terminal.sum()),
        'completed_gcs_action_requests': complete_req,
        'completed_gcs_data_admitted_to_tx_queue': complete_admit,
        'completed_gcs_offered': complete_off,
        'completed_gcs_received': complete_rx,
        'completed_episode_delivery_ratio_percent': (
            None if completed_invalid else (100.0 * complete_rx / complete_off if complete_off else None)
        ),
        'completed_mean_gcs_e2e_delay_ms': (
            None if completed_invalid else (float(complete_delay / complete_arrivals / 1000.)
                                             if complete_arrivals else None)
        ),
        'completed_mean_gcs_upstream_ttl_attempts': (
            None if completed_invalid else (float(complete_hops / complete_arrivals)
                                             if complete_arrivals else None)
        ),
        'completed_gcs_wire_bits': complete_bits,
        'completed_hello_generations': complete_hello,
        'completed_unreceived_censored_by_reset': complete_censored,
        'active_episode_gcs_action_requests': int(current_requested[active].sum()),
        'active_episode_gcs_data_admitted_to_tx_queue': int(current_admitted[active].sum()),
        'active_episode_gcs_offered': int(current_offered[active].sum()),
        'active_episode_gcs_received': int(current_received[active].sum()),
        'active_episode_pending_unreceived': int(current_outstanding[active].sum()),
        'active_episode_hello_generations': int(current_hello[active].sum()),
        'active_dsdv_trigger_generated': int(triggered_generated[active].sum()),
        'active_dsdv_trigger_received': int(triggered_received[active].sum()),
        'active_dsdv_trigger_rebroadcast': int(triggered_rebroadcast[active].sum()),
        'active_dsdv_control_enqueued': int(control_enqueued[active].sum()),
        'active_dsdv_control_lost': int(control_lost[active].sum()),
        'active_dsdv_control_pending': int(control_backlog[active].sum()),
        'active_dsdv_control_max_backlog': (
            int(control_backlog[active].max()) if active.any() else 0),
        'control_fifo_capacity_per_radio': DSDV_CTRL_CAP,
        'active_episode_gcs_wire_bits': int(current_bits[active].sum()),
        'active_episode_received_delay_sum_us': int(current_delay[active].sum()),
        'all_at_stop_gcs_action_requests': int(historical_requested.sum() + current_requested.sum()),
        'all_at_stop_gcs_data_admitted_to_tx_queue': int(historical_admitted.sum() + current_admitted.sum()),
        'all_at_stop_gcs_offered': overall_off,
        'all_at_stop_gcs_received': overall_rx,
        'all_at_stop_delivery_ratio_percent': (
            None if all_invalid else (100.0 * overall_rx / overall_off if overall_off else None)
        ),
        'invalid_completed_pdr_episode_count': completed_invalid,
        'invalid_pdr_episode_count': all_invalid,
        'scientific_pdr_counter_valid': all_invalid == 0,
        'source_full_uavnetsim_equivalence_proven': False,
        'pdr_limitations': (
            'Action requests, DATA offered after destination routing, and DATA '
            'admitted to the packet queue have different denominators. '
            'Original UavNetSim generates DATA independently of RL GCS action. '
            'A completed episode counts any packet not delivered before the '
            'episode closes as undelivered (including in-flight). The cohort '
            'clock is censored on reset/terminal; this is GCS mission PDR, '
            'not original UavNetSim simulator-wide DATA PDR or at-stop maturity.'
        ),
    }
