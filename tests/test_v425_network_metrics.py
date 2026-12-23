"""Tests for V425 Group 2 FANET network metrics (avg_hops + PDR + E2E delay)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from baselines_clean.network_metrics_v425 import DERIVED_NET_KEYS
from baselines_clean.v419_wandb_three_sections import (
    WANDB_ESSENTIAL_KEYS,
    evaluation_points,
    filter_essential_wandb_payload,
    training_point,
)
from scripts.sync_hf_to_wandb_v425 import extract_scalar_series


def test_group2_fanet_metrics_all_sections():
    assert DERIVED_NET_KEYS == ('avg_hops',)
    for sec in ('Training', 'Evaluation', 'Test'):
        for key in ('avg_hops', 'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms'):
            assert f'{sec}/{key}' in WANDB_ESSENTIAL_KEYS

    summary = {
        'train_outer_step_end': 25,
        'mean_gcs_matured_pdr_pct': 95.5,
        'mean_gcs_e2e_delay_ms': 3.5,
    }
    extra = {'net_gcs_hops_events': 33.0, 'net_gcs_arrivals_events': 20.0}
    pt_train = filter_essential_wandb_payload(training_point(summary, step=25, extra=extra))
    assert pt_train['Training/avg_hops'] == pytest.approx(1.65)
    assert pt_train['Training/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert pt_train['Training/gcs_e2e_delay_ms'] == pytest.approx(3.5)

    eval_rec = {
        'vector_step': 25,
        'metrics': {
            'gcs_matured_pdr_pct': 95.8,
            'gcs_e2e_delay_ms': 3.4,
            'diagnostics': {
                'sum_net_gcs_hops_events': 330.0,
                'sum_net_gcs_arrivals_events': 200.0,
            },
        },
    }
    pt_eval = filter_essential_wandb_payload(evaluation_points([eval_rec])[0])
    assert pt_eval['Evaluation/avg_hops'] == pytest.approx(1.65)
    assert pt_eval['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(95.8)
    assert pt_eval['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(3.4)


def test_bridge_derives_group2_avg_hops(tmp_path: Path):
    tr = tmp_path / 'train'
    ev = tmp_path / 'eval'
    tr.mkdir()
    ev.mkdir()
    (tr / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {
            'Training/vector_step': 25,
            'Training/critic_loss': 0.1,
            'Training/net_gcs_hops_events': 33.0,
            'Training/net_gcs_arrivals_events': 20.0,
        }}) + '\n',
        encoding='utf8',
    )
    (tr / 'fig10_training_windows.jsonl').write_text(
        json.dumps({
            'train_outer_step_end': 25,
            'mean_gcs_matured_pdr_pct': 95.5,
            'mean_gcs_e2e_delay_ms': 3.6,
        }) + '\n',
        encoding='utf8',
    )
    diag = {'sum_net_gcs_hops_events': 330.0, 'sum_net_gcs_arrivals_events': 200.0}
    (ev / 'validation_snapshots.jsonl').write_text(
        json.dumps({'vector_step': 25, 'metrics': {
            'gcs_matured_pdr_pct': 95.5,
            'gcs_e2e_delay_ms': 3.6,
            'diagnostics': diag,
        }}) + '\n',
        encoding='utf8',
    )
    (ev / 'best_validation.json').write_text(json.dumps({'best_actor_step': 25}), encoding='utf8')
    (ev / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': 1000, 'metrics': {
            'gcs_matured_pdr_pct': 95.4,
            'gcs_e2e_delay_ms': 3.48,
            'diagnostics': diag,
        }}),
        encoding='utf8',
    )
    series = extract_scalar_series(tr, ev)
    assert series['training'][0]['Training/avg_hops'] == pytest.approx(1.65)
    assert series['evaluation'][0]['Evaluation/avg_hops'] == pytest.approx(1.65)
    assert series['test']['Test/avg_hops'] == pytest.approx(1.65)
    assert 'Evaluation/mean_aoi' not in series['evaluation'][0]
    assert 'Evaluation/traffic_offered_pkts' not in series['evaluation'][0]
