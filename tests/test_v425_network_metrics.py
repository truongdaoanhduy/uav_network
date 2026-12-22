"""Tests for V425 passive derived network metrics across Training/Eval/Test W&B."""
from __future__ import annotations

import pytest
from baselines_clean.network_metrics_v425 import DERIVED_NET_KEYS, compute_derived_network_metrics
from baselines_clean.v419_wandb_three_sections import (
    WANDB_ESSENTIAL_KEYS,
    evaluation_points,
    filter_essential_wandb_payload,
    training_point,
)


def test_derived_network_metrics_all_sections():
    summary = {
        'train_outer_step_end': 25,
        'mean_episode_length': 200.0,
        'mean_gcs_true_targets': 12.0,
        'mean_gcs_uncertainty_sum': 200.0,
        'matured_valid_episodes': 10,
        'matured_valid_offered': 2400,
    }
    extra = {
        'net_gcs_hops_events': 33.0,
        'net_gcs_arrivals_events': 20.0,
        'net_gcs_bits_events': 800.0,
        'env_aoi': 0.5,
        'local_gcs_target_gap': 0.5,
    }
    pt_train = training_point(summary, step=25, extra=extra)
    filtered_train = filter_essential_wandb_payload(pt_train)
    for k in DERIVED_NET_KEYS:
        assert f'Training/{k}' in filtered_train
        assert f'Evaluation/{k}' in WANDB_ESSENTIAL_KEYS
        assert f'Test/{k}' in WANDB_ESSENTIAL_KEYS
    assert filtered_train['Training/traffic_offered_pkts'] == pytest.approx(240.0)
    assert filtered_train['Training/comm_eff_targets_per_100pkt'] == pytest.approx(5.0)
    assert filtered_train['Training/avg_hops'] == pytest.approx(1.65)
    assert filtered_train['Training/mean_aoi'] == pytest.approx(0.5)
    assert filtered_train['Training/comm_eff_unc_red_per_kb'] == pytest.approx(10.0)
    assert filtered_train['Training/gcs_sync_rate_pct'] == pytest.approx(96.0)

    eval_rec = {
        'vector_step': 25,
        'metrics': {
            **summary,
            'diagnostics': {
                'sum_net_gcs_hops_events': 330.0,
                'sum_net_gcs_arrivals_events': 200.0,
                'sum_net_gcs_bits_events': 160000.0,
                'mean_step_env_aoi': 0.5,
                'final_local_gcs_target_gap': 0.5,
            },
        },
    }
    pt_eval = filter_essential_wandb_payload(evaluation_points([eval_rec])[0])
    for k in DERIVED_NET_KEYS:
        assert f'Evaluation/{k}' in pt_eval
    assert pt_eval['Evaluation/comm_eff_targets_per_100pkt'] == pytest.approx(5.0)
    assert pt_eval['Evaluation/comm_eff_unc_red_per_kb'] == pytest.approx(10.0)
