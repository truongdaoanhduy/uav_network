"""Tests for V425 Group 2 FANET network metrics (avg_hops + PDR + E2E delay)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from baselines_clean.network_metrics_v425 import (
    DERIVED_NET_KEYS,
    PACKET_TTL_MS,
    STEADY_STATE_START_S,
    TOTAL_TARGETS,
    WANDB_NET_KEYS,
    compute_derived_network_metrics,
)
from baselines_clean.v419_wandb_three_sections import (
    WANDB_ESSENTIAL_KEYS,
    evaluation_points,
    filter_essential_wandb_payload,
    training_point,
)
from scripts.sync_hf_to_wandb_v425 import extract_scalar_series


def test_group2_fanet_metrics_all_sections():
    assert DERIVED_NET_KEYS == (
        'avg_hops',
        'task_norm_comm_eff',
        'penalized_e2e_delay_ms',
        'ss_gcs_pdr_pct',
        'ss_gcs_e2e_delay_ms',
        'ss_avg_hops',
        'ss_penalized_e2e_delay_ms',
        *WANDB_NET_KEYS,
    )
    assert WANDB_NET_KEYS == ('gcs_payload_pct', 'direct_ack_phy_fail_pct', 'gcs_payload_bps')
    assert PACKET_TTL_MS == pytest.approx(10_000.0)
    assert STEADY_STATE_START_S == pytest.approx(15.0)
    assert TOTAL_TARGETS == pytest.approx(25.0)
    for key in ('episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum', 'safety_violations'):
        assert f'Evaluation/{key}' in WANDB_ESSENTIAL_KEYS
    for key in ('gcs_matured_pdr_pct', 'gcs_e2e_delay_ms', *WANDB_NET_KEYS):
        assert f'Training/{key}' in WANDB_ESSENTIAL_KEYS
        assert f'Evaluation/{key}' in WANDB_ESSENTIAL_KEYS
        assert f'Test/{key}' in WANDB_ESSENTIAL_KEYS
    local_only = set(DERIVED_NET_KEYS) - set(WANDB_NET_KEYS)
    for sec in ('Training', 'Evaluation'):
        for key in (*local_only, 'ack_failures', 'packet_drops', 'radio_energy_j', 'mean_aoi_s', 'goodput_kbps'):
            assert f'{sec}/{key}' not in WANDB_ESSENTIAL_KEYS

    summary = {
        'train_outer_step_end': 25,
        'mean_gcs_true_targets': 12.5,
        'mean_gcs_matured_pdr_pct': 95.5,
        'mean_gcs_e2e_delay_ms': 3.5,
    }
    extra = {
        'net_gcs_hops_events': 33.0,
        'net_gcs_arrivals_events': 20.0,
        'net_ss_gcs_offered_events': 100.0,
        'net_ss_gcs_received_events': 94.0,
        'net_ss_gcs_arrivals_events': 94.0,
        'net_ss_gcs_delay_us_events': 376_000.0,
        'net_ss_gcs_hops_events': 188.0,
    }
    raw_train = training_point(summary, step=25, extra=extra)
    assert raw_train['Training/avg_hops'] == pytest.approx(1.65)
    assert raw_train['Training/penalized_e2e_delay_ms'] == pytest.approx(0.955 * 3.5 + 0.045 * 10_000.0)
    assert raw_train['Training/ss_gcs_pdr_pct'] == pytest.approx(94.0)
    assert raw_train['Training/ss_gcs_e2e_delay_ms'] == pytest.approx(4.0)
    assert raw_train['Training/ss_avg_hops'] == pytest.approx(2.0)
    pt_train = filter_essential_wandb_payload(raw_train)
    assert 'Training/avg_hops' not in pt_train
    assert 'Training/task_norm_comm_eff' not in pt_train
    assert 'Training/ss_penalized_e2e_delay_ms' not in pt_train
    assert pt_train['Training/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert pt_train['Training/gcs_e2e_delay_ms'] == pytest.approx(3.5)
    assert raw_train['Training/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert raw_train['Training/gcs_e2e_delay_ms'] == pytest.approx(3.5)
    assert raw_train['Training/task_norm_comm_eff'] == pytest.approx(0.955 * 0.5)
    assert raw_train['Training/ss_penalized_e2e_delay_ms'] == pytest.approx(0.94 * 4.0 + 0.06 * 10_000.0)

    eval_rec = {
        'vector_step': 25,
        'metrics': {
            'mean_gcs_true_targets': 15.0,
            'gcs_matured_pdr_pct': 95.8,
            'gcs_e2e_delay_ms': 3.4,
            'diagnostics': {
                'sum_net_gcs_hops_events': 330.0,
                'sum_net_gcs_arrivals_events': 200.0,
                'sum_net_ss_gcs_offered_events': 200.0,
                'sum_net_ss_gcs_received_events': 190.0,
                'sum_net_ss_gcs_arrivals_events': 190.0,
                'sum_net_ss_gcs_delay_us_events': 760_000.0,
                'sum_net_ss_gcs_hops_events': 380.0,
            },
        },
    }
    raw_eval = evaluation_points([eval_rec])[0]
    assert raw_eval['Evaluation/avg_hops'] == pytest.approx(1.65)
    assert raw_eval['Evaluation/penalized_e2e_delay_ms'] == pytest.approx(0.958 * 3.4 + 0.042 * 10_000.0)
    assert raw_eval['Evaluation/ss_gcs_pdr_pct'] == pytest.approx(95.0)
    assert raw_eval['Evaluation/ss_gcs_e2e_delay_ms'] == pytest.approx(4.0)
    assert raw_eval['Evaluation/ss_avg_hops'] == pytest.approx(2.0)
    pt_eval = filter_essential_wandb_payload(raw_eval)
    assert 'Evaluation/avg_hops' not in pt_eval
    assert 'Evaluation/task_norm_comm_eff' not in pt_eval
    assert 'Evaluation/ss_penalized_e2e_delay_ms' not in pt_eval
    assert pt_eval['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(95.8)
    assert pt_eval['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(3.4)
    assert raw_eval['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(95.8)
    assert raw_eval['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(3.4)
    assert raw_eval['Evaluation/task_norm_comm_eff'] == pytest.approx(0.958 * 0.6)
    assert raw_eval['Evaluation/ss_penalized_e2e_delay_ms'] == pytest.approx(0.95 * 4.0 + 0.05 * 10_000.0)


def test_q1_derived_metrics_edge_cases():
    # 0% PDR with no delivered packets still yields penalized delay = PACKET_TTL_MS.
    zero_pdr = compute_derived_network_metrics({
        'gcs_matured_pdr_pct': 0.0,
        'gcs_true_targets': 5.0,
        'gcs_e2e_delay_ms': None,
    })
    assert zero_pdr['task_norm_comm_eff'] == pytest.approx(0.0)
    assert zero_pdr['penalized_e2e_delay_ms'] == pytest.approx(PACKET_TTL_MS)

    # Boundary crossing at t=15 s: ss_received > ss_offered clamps p_ss to 1.0 (100%).
    cross = compute_derived_network_metrics({}, diagnostics={
        'sum_net_ss_gcs_offered_events': 10.0,
        'sum_net_ss_gcs_received_events': 11.0,
        'sum_net_ss_gcs_arrivals_events': 11.0,
        'sum_net_ss_gcs_delay_us_events': 44_000.0,
        'sum_net_ss_gcs_hops_events': 22.0,
    })
    assert cross['ss_gcs_pdr_pct'] == pytest.approx(100.0)
    assert cross['ss_gcs_e2e_delay_ms'] == pytest.approx(4.0)
    assert cross['ss_penalized_e2e_delay_ms'] == pytest.approx(4.0)

    # Invalid / NaN / bool values must be ignored cleanly.
    bad = compute_derived_network_metrics({
        'gcs_matured_pdr_pct': float('nan'),
        'gcs_true_targets': True,
        'gcs_e2e_delay_ms': -1.0,
    })
    assert bad == {}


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
            'Training/net_gcs_bits_events': 12480.0,
            'Training/net_ack_phy_ok_events': 19, 'Training/net_ack_phy_fail_events': 1,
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
    diag = {'sum_net_gcs_hops_events': 330.0, 'sum_net_gcs_arrivals_events': 200.0,
            'sum_net_gcs_bits_events': 124800.0,
            'sum_net_ack_phy_ok_events': 190, 'sum_net_ack_phy_fail_events': 10}
    (ev / 'validation_snapshots.jsonl').write_text(
        json.dumps({'vector_step': 25, 'metrics': {
            'gcs_matured_pdr_pct': 95.5,
            'gcs_e2e_delay_ms': 3.6,
            'diagnostics': diag, 'mean_episode_length': 10,
        }}) + '\n',
        encoding='utf8',
    )
    (ev / 'best_validation.json').write_text(json.dumps({'best_actor_step': 25}), encoding='utf8')
    (ev / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': 1000, 'metrics': {
            'gcs_matured_pdr_pct': 95.4,
            'gcs_e2e_delay_ms': 3.48,
            'diagnostics': diag, 'mean_episode_length': 10,
        }}),
        encoding='utf8',
    )
    series = extract_scalar_series(tr, ev)
    from scripts.sync_hf_to_wandb_v425 import _ESSENTIAL_KEYS as BRIDGE_ESSENTIAL_KEYS
    assert BRIDGE_ESSENTIAL_KEYS == WANDB_ESSENTIAL_KEYS
    assert 'Training/avg_hops' not in series['training'][0]
    assert 'Evaluation/avg_hops' not in series['evaluation'][0]
    assert series['training'][0]['Training/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert series['evaluation'][0]['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert 'Test/gcs_matured_pdr_pct' in series['test']
    for sec, point in [('Training', series['training'][0]), ('Evaluation', series['evaluation'][0]),
                       ('Test', series['test'])]:
        assert point[sec+'/gcs_payload_pct'] == pytest.approx(100 * 64 / 624)
        assert point[sec+'/direct_ack_phy_fail_pct'] == pytest.approx(5)
        assert point[sec+'/gcs_payload_bps'] == pytest.approx(1280)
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
            {
                'train_outer_step_end': 25,
                'mean_episode_return': 12.5,
                'mean_gcs_true_targets': 12.5,
                'mean_gcs_matured_pdr_pct': 80.0,
            },
            step=25,
            extra={
                'net_gcs_hops_events': 30.0,
                'net_gcs_arrivals_events': 10.0,
                'net_ss_gcs_offered_events': 100.0,
                'net_ss_gcs_received_events': 90.0,
                'net_ss_gcs_arrivals_events': 90.0,
                'net_ss_gcs_delay_us_events': 360_000.0,
            },
        )
        assert pt['Training/avg_hops'] == pytest.approx(3.0)
        assert pt['Training/task_norm_comm_eff'] == pytest.approx(0.8 * 0.5)
        assert pt['Training/ss_penalized_e2e_delay_ms'] == pytest.approx(0.9 * 4.0 + 0.1 * 10_000.0)
        assert wb.emit_training(pt) is True
        assert logged
        assert pt['Training/gcs_matured_pdr_pct'] == pytest.approx(80.0) and 'Training/gcs_matured_pdr_pct' not in logged[0]
        assert 'Training/avg_hops' not in logged[0]
        assert 'Training/task_norm_comm_eff' not in logged[0]
        assert 'Training/ss_penalized_e2e_delay_ms' not in logged[0]
        assert logged[0]['env_step'] == 25 * 1024 and 'training_episodes' in logged[0]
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



def test_no_cross_source_counter_or_summary_mixing():
    """Regressions for Bugs #2, #5, #6: coherent source selection & param validation."""
    # Bug #2: diag has ss_offered=0.0, must NOT mix diag numerator with step_extra denominator.
    mixed = compute_derived_network_metrics(
        {},
        diagnostics={
            'sum_net_ss_gcs_received_events': 5.0,
            'sum_net_ss_gcs_offered_events': 0.0,
        },
        step_extra={
            'net_ss_gcs_received_events': 10.0,
            'net_ss_gcs_offered_events': 20.0,
        },
    )
    assert 'ss_gcs_pdr_pct' not in mixed

    # Bug #5: summary explicitly owns gcs_e2e_delay_ms=None -> must NOT fall back to step_extra.
    no_mix_delay = compute_derived_network_metrics(
        {'mean_gcs_matured_pdr_pct': 80.0, 'mean_gcs_e2e_delay_ms': None},
        step_extra={'gcs_e2e_delay_ms': 4.0},
    )
    assert 'penalized_e2e_delay_ms' not in no_mix_delay

    # Bug #5: aligned mean_* precedence when both mean_* and bare keys exist in summary.
    aligned = compute_derived_network_metrics({
        'mean_gcs_matured_pdr_pct': 80.0,
        'gcs_matured_pdr_pct': 20.0,
        'mean_gcs_true_targets': 20.0,
        'gcs_true_targets': 5.0,
        'mean_gcs_e2e_delay_ms': 5.0,
        'gcs_e2e_delay_ms': 50.0,
    })
    assert aligned['task_norm_comm_eff'] == pytest.approx(0.8 * 0.8)
    assert aligned['penalized_e2e_delay_ms'] == pytest.approx(0.8 * 5.0 + 0.2 * PACKET_TTL_MS)

    # Bug #6: invalid total_targets / packet_ttl_ms (None, bool, inf) handled safely.
    bad_params = compute_derived_network_metrics(
        {'gcs_matured_pdr_pct': 50.0, 'gcs_true_targets': 10.0, 'gcs_e2e_delay_ms': 5.0},
        total_targets=None,  # type: ignore[arg-type]
        packet_ttl_ms=True,  # type: ignore[arg-type]
    )
    assert 'task_norm_comm_eff' not in bad_params
    assert 'penalized_e2e_delay_ms' not in bad_params


def test_bridge_fresh_override_and_spool_backfill(tmp_path: Path):
    """Regressions for Bugs #3 & #8: fresh fig10 overrides stale derived; spool backfills."""
    tr = tmp_path / 'train'
    tr.mkdir()
    # Bug #3: stale derived key in training_diagnostics.jsonl must be refreshed by fig10.
    (tr / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {
            'Training/vector_step': 25,
            'Training/critic_loss': 0.2,
            'Training/task_norm_comm_eff': 0.01,
            'Training/penalized_e2e_delay_ms': 9999.0,
        }}) + '\n',
        encoding='utf8',
    )
    (tr / 'fig10_training_windows.jsonl').write_text(
        json.dumps({
            'train_outer_step_end': 25,
            'mean_gcs_true_targets': 25.0,
            'mean_gcs_matured_pdr_pct': 100.0,
            'mean_gcs_e2e_delay_ms': 3.0,
        }) + '\n',
        encoding='utf8',
    )
    # Bug #8: spool-only step 50 with raw scalars backfills derived keys.
    (tr / 'wandb_pending_scalars.jsonl').write_text(
        json.dumps({
            'Training/vector_step': 50,
            'Training/gcs_confirmed_targets': 12.5,
            'Training/gcs_matured_pdr_pct': 80.0,
            'Training/gcs_e2e_delay_ms': 4.0,
        }) + '\n' + json.dumps({
            'Evaluation/vector_step': 50,
            'Evaluation/gcs_confirmed_targets': 20.0,
            'Evaluation/gcs_matured_pdr_pct': 90.0,
            'Evaluation/gcs_e2e_delay_ms': 2.0,
        }) + '\n' + json.dumps({
            'Test/best_actor_step': 50,
            'Test/gcs_confirmed_targets': 25.0,
            'Test/gcs_matured_pdr_pct': 95.0,
            'Test/gcs_e2e_delay_ms': 3.0,
        }) + '\n',
        encoding='utf8',
    )
    series = extract_scalar_series(tr, None)
    p25 = series['training'][0]
    assert p25['Training/critic_loss'] == pytest.approx(0.2)
    assert p25['Training/gcs_matured_pdr_pct'] == pytest.approx(100.0)
    assert 'Training/task_norm_comm_eff' not in p25
    assert 'Training/penalized_e2e_delay_ms' not in p25

    p50 = series['training'][1]
    assert p50['Training/gcs_matured_pdr_pct'] == pytest.approx(80.0)
    assert p50['Training/gcs_e2e_delay_ms'] == pytest.approx(4.0)
    assert 'Training/task_norm_comm_eff' not in p50
    assert 'Training/penalized_e2e_delay_ms' not in p50
    e50 = series['evaluation'][0]
    assert e50['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(90.0) and e50['Evaluation/gcs_confirmed_targets'] == pytest.approx(20.0)
    assert e50['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(2.0)
    assert series['test']['Test/gcs_matured_pdr_pct'] == pytest.approx(95.0)
    assert series['test']['Test/gcs_e2e_delay_ms'] == pytest.approx(3.0)


def test_local_phase_data_backfills_historical_training_diagnostics(tmp_path: Path):
    """Regression for Bug #9: local_phase_data backfills DERIVED_NET_KEYS on old logs."""
    from scripts.v419_wandb_three_sections import local_phase_data

    (tmp_path / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {
            'Training/vector_step': 25,
            'Training/gcs_confirmed_targets': 12.5,
            'Training/gcs_matured_pdr_pct': 80.0,
            'Training/gcs_e2e_delay_ms': 5.0,
        }}) + '\n',
        encoding='utf8',
    )
    data = local_phase_data(tmp_path, phase='training')
    pt = data['training'][0]
    assert pt['Training/task_norm_comm_eff'] == pytest.approx(0.8 * 0.5)
    assert pt['Training/penalized_e2e_delay_ms'] == pytest.approx(0.8 * 5.0 + 0.2 * 10_000.0)


def test_payload_and_ack_network_only():
    ext = dict(net_gcs_bits_events=1312, net_gcs_arrivals_events=2,
               net_ack_phy_fail_events=0, net_ack_phy_ok_events=7)
    point = filter_essential_wandb_payload(training_point({'train_outer_step_end': 1}, step=1, extra=ext))
    assert point['Training/gcs_payload_bps'] == 192
    assert point['Training/gcs_payload_pct'] == pytest.approx(100 * 192 / 1312)
    assert point['Training/direct_ack_phy_fail_pct'] == 0
    diag = {'sum_'+k: v for k, v in ext.items()}
    m = dict(mean_episode_length=4, diagnostics=diag)
    ev = filter_essential_wandb_payload(evaluation_points([dict(vector_step=0, metrics=m)])[0])
    assert ev['Evaluation/gcs_payload_bps'] == 48
    assert ev['Evaluation/direct_ack_phy_fail_pct'] == 0
    partial = dict(sum_net_gcs_bits_events=1312, sum_net_ack_phy_ok_events=7)
    keys = set(WANDB_NET_KEYS)
    assert not keys.intersection(compute_derived_network_metrics({}, diagnostics=partial, step_extra=ext))
    for bad in (-1, 5, float('nan'), True, None):
        broken = dict(ext, net_gcs_bits_events=bad, net_ack_phy_ok_events=0)
        assert not keys.intersection(compute_derived_network_metrics({}, step_extra=broken))
    empty = dict.fromkeys(ext, 0)
    vals = compute_derived_network_metrics({}, step_extra=empty)
    assert {k: vals[k] for k in keys if k in vals} == {'gcs_payload_bps': 0.0}

    # A different header profile or time base must not reuse the default conversion.
    cfg = dict(data_frame_profile='uavnetsim_header', dt_s=0.5, mean_episode_length=4)
    vals = compute_derived_network_metrics(cfg, diagnostics=diag)
    assert vals['gcs_payload_bps'] == pytest.approx((1312 - 2 * 464) / 2)
    assert 'gcs_payload_bps' not in compute_derived_network_metrics({}, diagnostics=diag)
    assert 'gcs_payload_pct' not in compute_derived_network_metrics(
        {'data_frame_profile': 'unknown'}, diagnostics=diag)


def test_gcs_payload_pct_small_sample_gate_and_online_allowlist():
    from baselines_clean.network_metrics_v425 import (
        MIN_GCS_PAYLOAD_ARRIVALS_PER_EP,
        MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP,
        ONLINE_CURVE_KEYS,
        ONLINE_TEST_KEYS,
    )
    assert 'direct_ack_phy_fail_pct' not in ONLINE_CURVE_KEYS
    assert ONLINE_CURVE_KEYS == (
        'episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum',
        'safety_violations', 'gcs_payload_pct',
    )
    assert 'gcs_matured_pdr_pct' in ONLINE_TEST_KEYS
    assert 'ss_gcs_pdr_pct' in ONLINE_TEST_KEYS

    # Eval/Test episode-sum gate: MASAC step=0 (~3.24 pkts/ep) must omit gcs_payload_pct.
    header_bits = 8 * (12 + 58)  # 560 bits/pkt
    for low_arr in (3.24, MIN_GCS_PAYLOAD_ARRIVALS_PER_EP - 0.01):
        diag = {
            'sum_net_gcs_arrivals_events': low_arr,
            'sum_net_gcs_bits_events': low_arr * (header_bits + 1200.0),
        }
        res = compute_derived_network_metrics({'mean_episode_length': 200}, diagnostics=diag)
        assert 'gcs_payload_pct' not in res
        assert 'gcs_payload_bps' in res

    diag_ok = {
        'sum_net_gcs_arrivals_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_EP,
        'sum_net_gcs_bits_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_EP * (header_bits + 440.0),
    }
    res_ok = compute_derived_network_metrics({'mean_episode_length': 200}, diagnostics=diag_ok)
    assert res_ok['gcs_payload_pct'] == pytest.approx(44.0)

    # Training per-step gate: <0.1 pkts/step omitted, >=0.1 pkts/step kept.
    tr_low = {
        'net_gcs_arrivals_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP * 0.5,
        'net_gcs_bits_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP * 0.5 * (header_bits + 440.0),
    }
    assert 'gcs_payload_pct' not in compute_derived_network_metrics({}, step_extra=tr_low)
    tr_ok = {
        'net_gcs_arrivals_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP,
        'net_gcs_bits_events': MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP * (header_bits + 440.0),
    }
    assert compute_derived_network_metrics({}, step_extra=tr_ok)['gcs_payload_pct'] == pytest.approx(44.0)
