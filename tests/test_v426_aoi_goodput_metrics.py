"""Tests for V426 AoI (mean_aoi_s, p95_aoi_s) and goodput_kbps FANET metrics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from baselines_clean.v419_wandb_three_sections import (
    ThreeSectionWandb,
    WANDB_ESSENTIAL_KEYS,
    evaluation_points,
    filter_essential_wandb_payload,
    training_point,
)
from baselines_clean.wandb_curves_v425 import (
    compute_test_table1_scalars,
    extract_eval_network_scalars,
    extract_train_network_scalars,
)


def test_train_eval_test_aoi_and_goodput_extraction():
    # Training step diagnostics (per-step env_aoi in steps, net_gcs_bits_events in bits/step)
    tr = extract_train_network_scalars(
        {'env_aoi': 2.5, 'net_gcs_bits_events': 48_000.0},
        horizon=200,
    )
    assert tr['mean_aoi_s'] == pytest.approx(2.5)
    assert tr['goodput_kbps'] == pytest.approx(48.0)

    # Invalid / negative / bool inputs are ignored cleanly
    bad = extract_train_network_scalars(
        {'env_aoi': float('nan'), 'net_gcs_bits_events': -10.0},
        horizon=200,
    )
    assert 'mean_aoi_s' not in bad
    assert 'goodput_kbps' not in bad

    # Evaluation episode-aggregate diagnostics
    ev_metrics = {
        'mean_episode_length': 200.0,
        'diagnostics': {
            'mean_step_env_aoi': 1.885,
            'sum_net_gcs_bits_events': 2_000_000.0,
        },
    }
    ev = extract_eval_network_scalars(ev_metrics)
    assert ev['mean_aoi_s'] == pytest.approx(1.885)
    # 2,000,000 bits / (200 s * 1000) = 10.0 kbps
    assert ev['goodput_kbps'] == pytest.approx(10.0)

    # Test held-out episode records -> mean_aoi_s, p95_aoi_s, goodput_kbps
    aois = [float(i) for i in range(1, 21)]
    ep_recs = [
        {
            'episode_length': 200.0,
            'gcs_cohort_matured': True,
            'gcs_data_offered': 100,
            'gcs_data_received': 95,
            'gcs_e2e_delay_ms': 3.5,
            'diagnostics': {
                'mean_step_env_aoi': a,
                'sum_net_gcs_bits_events': 4_000_000.0,
            },
        }
        for a in aois
    ]
    test_scalars = compute_test_table1_scalars(
        {'mean_episode_length': 200.0, 'diagnostics': {}},
        ep_recs,
    )
    assert test_scalars['mean_aoi_s'] == pytest.approx(float(np.mean(aois)))
    assert test_scalars['p95_aoi_s'] == pytest.approx(float(np.percentile(aois, 95)))
    assert test_scalars['goodput_kbps'] == pytest.approx(20.0)

    # Corrupted NaN/Inf/bool offered/received values must not poison pdr_weighted_pct
    sanitized = compute_test_table1_scalars({}, [
        {'gcs_cohort_matured': True, 'gcs_data_offered': float('nan'), 'gcs_data_received': 10},
        {'gcs_cohort_matured': True, 'gcs_data_offered': True, 'gcs_data_received': 10},
        {'gcs_cohort_matured': True, 'gcs_data_offered': 100, 'gcs_data_received': 80},
    ])
    assert sanitized['pdr_weighted_pct'] == pytest.approx(80.0)


def test_wandb_essential_keys_and_emit_training_accept_aoi_goodput(tmp_path):
    # The local spool retains PDR and delay even when only Test publishes them.
    # AoI / goodput / aux network metrics remain in local JSONL/extraction only.
    for sec in ('Training', 'Evaluation', 'Test'):
        assert f'{sec}/gcs_matured_pdr_pct' in WANDB_ESSENTIAL_KEYS
        assert f'{sec}/gcs_e2e_delay_ms' in WANDB_ESSENTIAL_KEYS
        assert f'{sec}/mean_aoi_s' not in WANDB_ESSENTIAL_KEYS
        assert f'{sec}/goodput_kbps' not in WANDB_ESSENTIAL_KEYS
    assert 'Test/pdr_weighted_pct' in WANDB_ESSENTIAL_KEYS
    assert 'Test/e2e_delay_ms_p95' in WANDB_ESSENTIAL_KEYS
    assert 'Test/p95_aoi_s' not in WANDB_ESSENTIAL_KEYS

    pt = training_point(
        {'train_outer_step_end': 10, 'mean_episode_return': 100.0, 'mean_gcs_matured_pdr_pct': 92.5, 'mean_gcs_e2e_delay_ms': 4.2},
        step=10,
        extra={'env_aoi': 1.75, 'net_gcs_bits_events': 32_000.0, 'net_gcs_arrivals_events': 40.0,
               'net_ack_phy_ok_events': 95.0, 'net_ack_phy_fail_events': 5.0},
    )
    assert pt['Training/mean_aoi_s'] == pytest.approx(1.75)
    assert pt['Training/goodput_kbps'] == pytest.approx(32.0)
    compact = filter_essential_wandb_payload(pt)
    assert compact['Training/gcs_matured_pdr_pct'] == pytest.approx(92.5)
    assert compact['Training/gcs_e2e_delay_ms'] == pytest.approx(4.2)
    assert 'Training/mean_aoi_s' not in compact
    assert 'Training/goodput_kbps' not in compact

    ev_pt = evaluation_points([{
        'vector_step': 10,
        'metrics': {
            'mean_episode_length': 200.0,
            'gcs_matured_pdr_pct': 94.0,
            'gcs_e2e_delay_ms': 3.8,
            'diagnostics': {
                'mean_step_env_aoi': 1.5,
                'sum_net_gcs_bits_events': 3_000_000.0,
            },
        },
    }])[0]
    assert ev_pt['Evaluation/mean_aoi_s'] == pytest.approx(1.5)
    assert ev_pt['Evaluation/goodput_kbps'] == pytest.approx(15.0)
    ev_compact = filter_essential_wandb_payload(ev_pt)
    assert ev_compact['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(94.0)
    assert ev_compact['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(3.8)
    assert 'Evaluation/mean_aoi_s' not in ev_compact
    assert 'Evaluation/goodput_kbps' not in ev_compact

    logged = []

    class _FakeRun:
        id = 'run_v426'
        summary = {}
        config = SimpleNamespace(update=lambda *a, **k: None)

        def define_metric(self, *a, **k):
            pass

        def log(self, payload):
            logged.append(dict(payload))

        def finish(self):
            pass

    fake_wandb = SimpleNamespace(Settings=lambda **kw: kw, init=lambda **kw: _FakeRun())
    wb = ThreeSectionWandb(
        tmp_path, project='uav_v425_baselines', entity='test',
        algo='matd3', seed=44, mode='online', wandb_module=fake_wandb,
        config={'num_envs': 1024},
    )
    try:
        assert wb.emit_training(pt) is True
        assert 'Training/gcs_matured_pdr_pct' not in logged[0]
        assert logged[0]['Training/gcs_payload_pct'] == pytest.approx(30.0)
        assert 'Training/gcs_e2e_delay_ms' not in logged[0]
        assert logged[0]['Training/direct_ack_phy_fail_pct'] == pytest.approx(5.0)
        assert 'Training/mean_aoi_s' not in logged[0]
        assert 'Training/goodput_kbps' not in logged[0]
    finally:
        wb.close()
