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
def test_emit_training_accepts_avg_hops_and_multiseed(tmp_path):
    """Regression: emit_training must allow DERIVED_NET_KEYS (avg_hops) and non-44 seeds."""
    from types import SimpleNamespace
    from baselines_clean.v419_wandb_three_sections import ThreeSectionWandb

    logged = []

    class _FakeRun:
        def __init__(self):
            self.id = 'run45'
            self.summary = {}
            self.config = SimpleNamespace(update=lambda *a, **k: None)

        def define_metric(self, *a, **k):
            pass

        def log(self, payload):
            logged.append(dict(payload))

        def finish(self):
            pass

    fake_wandb = SimpleNamespace(
        Settings=lambda **kw: kw,
        init=lambda **kw: _FakeRun(),
    )
    wb = ThreeSectionWandb(
        tmp_path, project='uav_v425_baselines', entity='test',
        algo='matd3', seed=45, mode='online', wandb_module=fake_wandb,
        config={'num_envs': 1024},
    )
    try:
        pt = training_point(
            {'train_outer_step_end': 25, 'mean_episode_return': 12.5},
            step=25,
            extra={'net_gcs_hops_events': 30.0, 'net_gcs_arrivals_events': 10.0},
        )
        assert pt['Training/avg_hops'] == pytest.approx(3.0)
        assert wb.emit_training(pt) is True
        assert logged and logged[0]['Training/avg_hops'] == pytest.approx(3.0)
    finally:
        wb.close()


def test_restore_jsonl_streaming_and_zero_byte_stub(tmp_path):
    """Regression: _restore_jsonl_from_zst_archives streams zstd shards and replaces 0-byte stubs."""
    import json
    import zstandard as zstd
    from baselines_clean.hf_artifact_sync_v425 import _restore_jsonl_from_zst_archives

    target = tmp_path / 'fig10_training_windows.jsonl'
    target.write_bytes(b'')  # 0-byte stub must not block restoration
    shards_dir = tmp_path / 'fig10_training_windows.jsonl.shards'
    shards_dir.mkdir()
    cctx = zstd.ZstdCompressor()
    (shards_dir / 's0.zst').write_bytes(cctx.compress(b'{"step": 1}\n'))
    (shards_dir / 's1.zst').write_bytes(cctx.compress(b'{"step": 2}\n'))
    (shards_dir / 'index.json').write_text(json.dumps({
        'shards': [
            {'file': 's0.zst', 'compression': 'zstd'},
            {'file': 's1.zst', 'compression': 'zstd'},
        ]
    }), encoding='utf8')
    _restore_jsonl_from_zst_archives(tmp_path)
    assert target.read_text(encoding='utf8') == '{"step": 1}\n{"step": 2}\n'


def test_export_marl_eval_streaming_and_heterogeneous_diagnostics(tmp_path):
    """Regression: _read_jsonl_any streams zstd/plain shards; CSV handles varying diag keys."""
    import csv
    import zstandard as zstd
    from scripts.export_marl_eval import aggregate_training_windows

    base = tmp_path / 'fig10_training_episodes.jsonl'
    shards = tmp_path / 'fig10_training_episodes.jsonl.shards'
    shards.mkdir()
    ep0 = dict(
        train_outer_step=1, world_id=0, episode_return=1.0, gcs_true_targets=10.0,
        gcs_uncertainty_sum=100.0, safety_uav_step_events=0.0,
    )
    ep1 = dict(
        train_outer_step=2, world_id=0, episode_return=2.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=50.0, safety_uav_step_events=1.0,
        diagnostics={'a': 1.0},
    )
    ep2 = dict(
        train_outer_step=2, world_id=1, episode_return=3.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=40.0, safety_uav_step_events=0.0,
        diagnostics={'a': 3.0, 'b': 2.0},
    )
    # Write shard 0 as streaming zstd (no content-size header) and shard 1 uncompressed.
    cctx = zstd.ZstdCompressor()
    with (shards / 's0.zst').open('wb') as raw, cctx.stream_writer(raw) as w:
        w.write((json.dumps(ep0) + '\n').encode('utf8'))
    (shards / 's1.jsonl').write_text(json.dumps(ep1) + '\n' + json.dumps(ep2) + '\n', encoding='utf8')
    (shards / 'index.json').write_text(json.dumps({
        'shards': [
            {'file': 's0.zst', 'compression': 'zstd'},
            {'file': 's1.jsonl', 'compression': 'none'},
        ]
    }), encoding='utf8')

    out_dir = tmp_path / 'out'
    windows = aggregate_training_windows(base, window_size=1, output_dir=out_dir)
    assert len(windows) == 3
    assert windows[2]['mean_a'] == pytest.approx(3.0)
    assert windows[2]['mean_b'] == pytest.approx(2.0)

    # Also verify multi-row chunk where diag_rows[1] introduces a key absent in diag_rows[0].
    windows2 = aggregate_training_windows(base, window_size=2, output_dir=out_dir)
    assert len(windows2) == 2
    with (out_dir / 'training_windows_k1.csv').open('r', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert 'mean_b' in rows[0] and rows[2]['mean_b'] == '2.0'

