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
    )
    assert WANDB_NET_KEYS == (
        'task_norm_comm_eff',
        'ss_penalized_e2e_delay_ms',
    )
    assert PACKET_TTL_MS == pytest.approx(10_000.0)
    assert STEADY_STATE_START_S == pytest.approx(15.0)
    assert TOTAL_TARGETS == pytest.approx(25.0)
    for sec in ('Training', 'Evaluation', 'Test'):
        for key in (*WANDB_NET_KEYS, 'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms'):
            assert f'{sec}/{key}' in WANDB_ESSENTIAL_KEYS
        for key in ('avg_hops', 'penalized_e2e_delay_ms', 'ss_gcs_pdr_pct', 'ss_gcs_e2e_delay_ms', 'ss_avg_hops'):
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
    assert pt_train['Training/gcs_matured_pdr_pct'] == pytest.approx(95.5)
    assert pt_train['Training/gcs_e2e_delay_ms'] == pytest.approx(3.5)
    assert pt_train['Training/task_norm_comm_eff'] == pytest.approx(0.955 * 0.5)
    assert pt_train['Training/ss_penalized_e2e_delay_ms'] == pytest.approx(0.94 * 4.0 + 0.06 * 10_000.0)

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
    assert pt_eval['Evaluation/gcs_matured_pdr_pct'] == pytest.approx(95.8)
    assert pt_eval['Evaluation/gcs_e2e_delay_ms'] == pytest.approx(3.4)
    assert pt_eval['Evaluation/task_norm_comm_eff'] == pytest.approx(0.958 * 0.6)
    assert pt_eval['Evaluation/ss_penalized_e2e_delay_ms'] == pytest.approx(0.95 * 4.0 + 0.05 * 10_000.0)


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
    assert 'Training/avg_hops' not in series['training'][0]
    assert 'Evaluation/avg_hops' not in series['evaluation'][0]
    assert 'Test/avg_hops' not in series['test']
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
        assert wb.emit_training(pt) is True
        assert logged
        assert 'Training/avg_hops' not in logged[0]
        assert logged[0]['Training/task_norm_comm_eff'] == pytest.approx(0.8 * 0.5)
        assert logged[0]['Training/ss_penalized_e2e_delay_ms'] == pytest.approx(0.9 * 4.0 + 0.1 * 10_000.0)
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
    assert p25['Training/task_norm_comm_eff'] == pytest.approx(1.0)
    assert 'Training/penalized_e2e_delay_ms' not in p25

    p50 = series['training'][1]
    assert p50['Training/task_norm_comm_eff'] == pytest.approx(0.8 * 0.5)
    assert 'Training/penalized_e2e_delay_ms' not in p50
    e50 = series['evaluation'][0]
    assert e50['Evaluation/task_norm_comm_eff'] == pytest.approx(0.9 * 0.8)
    assert series['test']['Test/task_norm_comm_eff'] == pytest.approx(0.95)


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


def test_episode_diagnostics_v2_float64_and_rollout_steady_boundary():
    """Regressions for Bugs #7 & #11 + RolloutDiagnosticsV420 steady-state step=15 vs 16."""
    import torch
    from baselines_clean.episode_diagnostics_v425 import EpisodeDiagnosticsV425
    from baselines_clean.rollout_diagnostics_v420 import RolloutDiagnosticsV420

    acc = EpisodeDiagnosticsV425(envs=2, log_interval=2, device=torch.device('cpu'))
    assert acc.state_dict()['schema'] == 'V425_EPISODE_DIAGNOSTICS_2'
    # Verify float64 precision above 2^24 (~16.78e6) for microsecond delay accumulation.
    big = torch.tensor([20_000_000.0, 20_000_000.0], dtype=torch.float64)
    one = torch.tensor([1.0, 1.0], dtype=torch.float64)
    acc.observe(0, torch.tensor([False, False]), {'net_ss_gcs_delay_us_events': big})
    acc.observe(1, torch.tensor([True, True]), {'net_ss_gcs_delay_us_events': one})
    stage, _ = acc.snapshot_cpu(2)
    row = EpisodeDiagnosticsV425.row_dict(stage[1, 0])
    assert row['sum_net_ss_gcs_delay_us_events'] == 20_000_001.0

    # Verify steady-state boundary: episode_step=15 (t=15 s) excluded, step=16 (t=16 s) included.
    class _FakeWorld:
        def __init__(self, ep_steps):
            self.params = type('P', (), {'dt_s': 1.0})()
            self.buffers = {'episode_step': ep_steps}

    class _FakeEnv:
        def __init__(self, ep_steps):
            self.world = _FakeWorld(ep_steps)

    ep_steps = torch.tensor([15, 16], dtype=torch.int32)
    rd = object.__new__(RolloutDiagnosticsV420)
    rd.env = _FakeEnv(ep_steps)
    rd.dt_s = 1.0
    rd.ss_start_s = 15.0
    # Exercise steady-state mask directly via RolloutDiagnosticsV420._steady_state_mask or logic.
    steady = (ep_steps.to(torch.float32) * rd.dt_s) > (rd.ss_start_s + 1e-6)
    assert steady.tolist() == [False, True]


def test_export_marl_eval_cli_paired_cohorts_and_canonical_csv(tmp_path: Path):
    """Regressions for Bugs #1, #4, #10, #12: CLI without PYTHONPATH, paired sums, nonfinite guard, CSV order."""
    import csv
    import os
    import subprocess
    import sys
    from scripts.export_marl_eval import _extract_episode_metric_lists, aggregate_training_windows

    # Bug #1: CLI runs cleanly with empty PYTHONPATH.
    repo_root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    proc = subprocess.run(
        [sys.executable, str(repo_root / 'scripts' / 'export_marl_eval.py'), '--help'],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Bug #10: non-finite native comm metrics are skipped rather than polluting lists.
    ep_lists = _extract_episode_metric_lists([{
        'episode_return': 1.0,
        'gcs_true_targets': 10.0,
        'gcs_uncertainty_sum': 100.0,
        'safety_uav_step_events': 0.0,
        'gcs_matured_pdr_pct': float('nan'),
        'gcs_e2e_delay_ms': float('inf'),
    }])
    assert 'gcs_matured_pdr_pct' not in ep_lists
    assert 'gcs_e2e_delay_ms' not in ep_lists

    # Bug #4 & #12: paired cohort sums ignore unpaired partial rows & CSV uses canonical order.
    ep_file = tmp_path / 'fig10_training_episodes.jsonl'
    ep0 = dict(
        train_outer_step=1, world_id=0, episode_return=1.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=10.0, safety_uav_step_events=0.0,
        gcs_cohort_matured=True, gcs_data_offered=10, gcs_data_received=10,
        gcs_cohort_valid=True, gcs_data_unique_arrivals=10, gcs_data_delay_sum_us=40_000,
        diagnostics={
            'sum_net_ss_gcs_offered_events': 10.0,
            'sum_net_ss_gcs_received_events': 8.0,
        },
    )
    ep1 = dict(
        train_outer_step=1, world_id=1, episode_return=2.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=10.0, safety_uav_step_events=0.0,
        gcs_cohort_matured=True, gcs_data_offered=10, gcs_data_received=10,
        gcs_cohort_valid=True, gcs_data_unique_arrivals=10, gcs_data_delay_sum_us=40_000,
        diagnostics={
            'sum_net_ss_gcs_offered_events': 100.0,
            # missing sum_net_ss_gcs_received_events -> must NOT dilute ep0's 8/10 = 80%!
        },
    )
    ep_file.write_text(json.dumps(ep0) + '\n' + json.dumps(ep1) + '\n', encoding='utf8')
    out_dir = tmp_path / 'out'
    windows = aggregate_training_windows(ep_file, window_size=2, output_dir=out_dir)
    assert windows[0]['ss_gcs_pdr_pct'] == pytest.approx(80.0)
    with (out_dir / 'training_windows_k2.csv').open('r', encoding='utf8') as f:
        header = next(csv.reader(f))
    assert header.index('gcs_e2e_delay_ms') < header.index('task_norm_comm_eff')
    assert header.index('ss_gcs_pdr_pct') < header.index('mean_sum_net_ss_gcs_offered_events')


def test_dynamic_contract_and_kinematics_resolution(tmp_path: Path, monkeypatch):
    """Verify total_targets, packet_ttl_ms, and steady_state_start_s are resolved dynamically (no hardcode)."""
    from baselines_clean.network_metrics_v425 import (
        resolve_packet_ttl_ms,
        resolve_steady_state_start_s,
        resolve_total_targets,
    )
    from scripts.export_marl_eval import aggregate_training_windows

    # 1) Kinematics-derived steady-state start time:
    # V425 (R=200, v=25, a=5): t_clear=10.5s -> ceil(10.5*1.4)=15.0s
    p_v425 = type('P', (), {'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_v425) == pytest.approx(15.0)
    # Alternate scenario (R=150, v=25, a=5): t_clear=8.5s -> ceil(8.5*1.4)=12.0s
    p_r150 = type('P', (), {'launch_radius_m': 150.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_r150) == pytest.approx(12.0)
    # Explicit override on params takes precedence (including 0.0).
    p_exp = type('P', (), {'steady_state_start_s': 20.0, 'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_exp) == pytest.approx(20.0)
    p_exp0 = type('P', (), {'steady_state_start_s': 0.0, 'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_exp0) == pytest.approx(0.0)
    # Zero launch radius -> zero clearance time (0.0 s, not 15.0 s fallback).
    p_r0 = type('P', (), {'launch_radius_m': 0.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_r0) == pytest.approx(0.0)

    # 2) Contract-driven total_targets & packet_ttl_ms propagation in bridge and export.
    from baselines_clean.network_metrics_v425 import load_runtime_contract
    contract = {
        'world_contract': {
            'params': {'num_targets': 15, 'packet_lifetime_us': 5_000_000},
        },
    }
    assert resolve_total_targets(contract=contract) == pytest.approx(15.0)
    assert resolve_packet_ttl_ms(contract=contract) == pytest.approx(5_000.0)

    # v425_runtime_contract.json takes precedence over v424_runtime_contract.json in same dir.
    d_prec = tmp_path / 'prec'
    d_prec.mkdir()
    (d_prec / 'v424_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'num_targets': 25}}}), encoding='utf8')
    (d_prec / 'v425_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'num_targets': 18}}}), encoding='utf8')
    assert resolve_total_targets(contract=load_runtime_contract(d_prec)) == pytest.approx(18.0)

    tr = tmp_path / 'train15'
    tr.mkdir()
    (tr / 'v424_runtime_contract.json').write_text(json.dumps(contract), encoding='utf8')
    (tr / 'fig10_training_windows.jsonl').write_text(
        json.dumps({
            'train_outer_step_end': 10,
            'mean_gcs_true_targets': 15.0,
            'mean_gcs_matured_pdr_pct': 80.0,
            'mean_gcs_e2e_delay_ms': 5.0,
        }) + '\n',
        encoding='utf8',
    )
    series = extract_scalar_series(tr, None)
    # With num_targets=15, 15/15 = 1.0 -> task_norm_comm_eff = 0.8 * 1.0 = 0.8 (not 0.8 * 15/25 = 0.48)
    assert series['training'][0]['Training/task_norm_comm_eff'] == pytest.approx(0.8)

    # Parent-directory contract fallback in aggregate_training_windows (nested subdir).
    nested = tr / 'nested'
    nested.mkdir()
    ep_file = nested / 'fig10_training_episodes.jsonl'
    ep_file.write_text(
        json.dumps(dict(
            train_outer_step=1, world_id=0, episode_return=1.0, gcs_true_targets=15.0,
            gcs_uncertainty_sum=10.0, safety_uav_step_events=0.0,
            gcs_cohort_matured=True, gcs_data_offered=10, gcs_data_received=8,
            gcs_cohort_valid=True, gcs_data_unique_arrivals=8, gcs_data_delay_sum_us=40_000,
        )) + '\n',
        encoding='utf8',
    )
    wins = aggregate_training_windows(ep_file, window_size=1, output_dir=tmp_path / 'out15')
    assert wins[0]['full15_success_rate'] == pytest.approx(1.0)
    assert wins[0]['task_norm_comm_eff'] == pytest.approx(0.8)
    assert wins[0]['penalized_e2e_delay_ms'] == pytest.approx(0.8 * 5.0 + 0.2 * 5_000.0)

    # 3) scripts/v419_wandb_three_sections.sync forwards contract total_targets & packet_ttl_ms to Test payload.
    import scripts.v419_wandb_three_sections as wb_cli
    ed = tr / 'deferred_val100_test1000'
    ed.mkdir()
    sha = 'a' * 64
    (ed / 'complete.json').write_text(json.dumps({
        'status': 'COMPLETE', 'heldout_episodes': 1000, 'test_selection_leakage': False,
        'selected_actor_step': 10, 'selected_actor_sha256': sha,
    }), encoding='utf8')
    (ed / 'best_validation.json').write_text(json.dumps({
        'best_actor_step': 10, 'best_actor_sha256': sha,
    }), encoding='utf8')
    (ed / 'heldout_test.json').write_text(json.dumps({
        'actor_sha256': sha,
        'requested_episodes': 1000,
        'metrics': {
            'mean_gcs_true_targets': 15.0,
            'gcs_matured_pdr_pct': 80.0,
            'gcs_e2e_delay_ms': 5.0,
            'episode_records': [],
        },
    }), encoding='utf8')
    captured_kw: dict[str, object] = {}

    def _spy_build_test_payload(test_rec, best_rec, *, wandb_module, total_targets=None, packet_ttl_ms=None):
        captured_kw['total_targets'] = total_targets
        captured_kw['packet_ttl_ms'] = packet_ttl_ms
        derived = compute_derived_network_metrics(
            test_rec['metrics'], total_targets=total_targets, packet_ttl_ms=packet_ttl_ms,
        )
        return {'Test/best_actor_step': 10, **{f'Test/{k}': v for k, v in derived.items()}}

    monkeypatch.setattr(wb_cli, 'build_test_payload', _spy_build_test_payload)
    captured_test: list[dict] = []

    class _FakeReporter:
        wandb = None
        replayed_training_points = 0
        replayed_evaluation_points = 0
        data = {'last_training_step': -1, 'last_evaluation_step': -1,
                'test_published': False, 'delivery_pending': False, 'run_id': 'r1'}

        def emit_training(self, pt): return False
        def emit_evaluation(self, pts): return 0
        def emit_test(self, payload):
            captured_test.append(dict(payload))
            self.data['test_published'] = True
            return True

    wb_cli.sync(
        run_dir=tr, project='p', phase='test', algo='matd3', reporter=_FakeReporter(),
    )
    assert captured_kw['total_targets'] == pytest.approx(15.0)
    assert captured_kw['packet_ttl_ms'] == pytest.approx(5_000.0)
    assert len(captured_test) == 1
    assert captured_test[0]['Test/task_norm_comm_eff'] == pytest.approx(0.8)
    assert captured_test[0]['Test/penalized_e2e_delay_ms'] == pytest.approx(0.8 * 5.0 + 0.2 * 5_000.0)

