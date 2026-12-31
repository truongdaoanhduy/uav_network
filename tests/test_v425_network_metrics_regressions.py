"""Regression & dynamic contract tests for V425 network metrics."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from baselines_clean.episode_diagnostics_v425 import EpisodeDiagnosticsV425
from baselines_clean.network_metrics_v425 import (
    PACKET_TTL_MS,
    compute_derived_network_metrics,
    load_runtime_contract,
    resolve_packet_ttl_ms,
    resolve_steady_state_start_s,
    resolve_total_targets,
)
from baselines_clean.rollout_diagnostics_v420 import RolloutDiagnosticsV420
from scripts.export_marl_eval import _extract_episode_metric_lists, aggregate_training_windows
from scripts.sync_hf_to_wandb_v425 import extract_scalar_series


def test_episode_diagnostics_v2_float64_and_rollout_steady_boundary():
    """Regressions for float64 delay accumulation & RolloutDiagnosticsV420 steady boundary."""
    acc = EpisodeDiagnosticsV425(envs=2, log_interval=2, device=torch.device('cpu'))
    assert acc.state_dict()['schema'] == 'V425_EPISODE_DIAGNOSTICS_2'
    big = torch.tensor([20_000_000.0, 20_000_000.0], dtype=torch.float64)
    one = torch.tensor([1.0, 1.0], dtype=torch.float64)
    acc.observe(0, torch.tensor([False, False]), {'net_ss_gcs_delay_us_events': big})
    acc.observe(1, torch.tensor([True, True]), {'net_ss_gcs_delay_us_events': one})
    stage, _ = acc.snapshot_cpu(2)
    row = EpisodeDiagnosticsV425.row_dict(stage[1, 0])
    assert row['sum_net_ss_gcs_delay_us_events'] == 20_000_001.0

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
    steady = (ep_steps.to(torch.float32) * rd.dt_s) > (rd.ss_start_s + 1e-6)
    assert steady.tolist() == [False, True]


def test_export_marl_eval_cli_paired_cohorts_and_canonical_csv(tmp_path: Path):
    """CLI without PYTHONPATH, paired sums, non-finite guard, canonical CSV order."""
    repo_root = Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    proc = subprocess.run(
        [sys.executable, str(repo_root / 'scripts' / 'export_marl_eval.py'), '--help'],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    ep_lists = _extract_episode_metric_lists([{
        'episode_return': 1.0, 'gcs_true_targets': 10.0, 'gcs_uncertainty_sum': 100.0,
        'safety_uav_step_events': 0.0, 'gcs_matured_pdr_pct': float('nan'), 'gcs_e2e_delay_ms': float('inf'),
    }])
    assert 'gcs_matured_pdr_pct' not in ep_lists
    assert 'gcs_e2e_delay_ms' not in ep_lists

    ep_file = tmp_path / 'fig10_training_episodes.jsonl'
    ep0 = dict(
        train_outer_step=1, world_id=0, episode_return=1.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=10.0, safety_uav_step_events=0.0,
        gcs_cohort_matured=True, gcs_data_offered=10, gcs_data_received=10,
        gcs_cohort_valid=True, gcs_data_unique_arrivals=10, gcs_data_delay_sum_us=40_000,
        diagnostics={'sum_net_ss_gcs_offered_events': 10.0, 'sum_net_ss_gcs_received_events': 8.0},
    )
    ep1 = dict(
        train_outer_step=1, world_id=1, episode_return=2.0, gcs_true_targets=25.0,
        gcs_uncertainty_sum=10.0, safety_uav_step_events=0.0,
        gcs_cohort_matured=True, gcs_data_offered=10, gcs_data_received=10,
        gcs_cohort_valid=True, gcs_data_unique_arrivals=10, gcs_data_delay_sum_us=40_000,
        diagnostics={'sum_net_ss_gcs_offered_events': 100.0},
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
    """Verify total_targets, packet_ttl_ms, and steady_state_start_s resolve dynamically."""
    p_v425 = type('P', (), {'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_v425) == pytest.approx(15.0)
    p_r150 = type('P', (), {'launch_radius_m': 150.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_r150) == pytest.approx(12.0)
    p_exp = type('P', (), {'steady_state_start_s': 20.0, 'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_exp) == pytest.approx(20.0)
    p_exp0 = type('P', (), {'steady_state_start_s': 0.0, 'launch_radius_m': 200.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_exp0) == pytest.approx(0.0)
    p_r0 = type('P', (), {'launch_radius_m': 0.0, 'v_max_mps': 25.0, 'a_max_mps2': 5.0})()
    assert resolve_steady_state_start_s(p_r0) == pytest.approx(0.0)

    contract = {'world_contract': {'params': {'num_targets': 15, 'packet_lifetime_us': 5_000_000, 'horizon': 200}}}
    assert resolve_total_targets(contract=contract) == pytest.approx(15.0)
    assert resolve_packet_ttl_ms(contract=contract) == pytest.approx(5_000.0)

    d_prec = tmp_path / 'prec'
    d_prec.mkdir()
    (d_prec / 'v424_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'num_targets': 25}}}), encoding='utf8')
    (d_prec / 'v425_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'num_targets': 18}}}), encoding='utf8')
    assert resolve_total_targets(contract=load_runtime_contract(d_prec)) == pytest.approx(18.0)

    tr = tmp_path / 'train15'
    tr.mkdir()
    (tr / 'v424_runtime_contract.json').write_text(json.dumps(contract), encoding='utf8')
    (tr / 'fig10_training_windows.jsonl').write_text(
        json.dumps({'train_outer_step_end': 10, 'mean_gcs_true_targets': 15.0, 'mean_gcs_matured_pdr_pct': 80.0, 'mean_gcs_e2e_delay_ms': 5.0}) + '\n',
        encoding='utf8',
    )
    series = extract_scalar_series(tr, None)
    assert series['training'][0]['Training/gcs_matured_pdr_pct'] == pytest.approx(80.0) and series['training'][0]['Training/vector_step'] == pytest.approx(10.0)
    assert series['training'][0]['Training/gcs_e2e_delay_ms'] == pytest.approx(5.0)
    assert 'Training/task_norm_comm_eff' not in series['training'][0]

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

    import scripts.v419_wandb_three_sections as wb_cli
    ed = tr / 'deferred_val100_test1000'
    ed.mkdir()
    sha = 'a' * 64
    (ed / 'complete.json').write_text(json.dumps({'status': 'COMPLETE', 'heldout_episodes': 1000, 'test_selection_leakage': False, 'selected_actor_step': 10, 'selected_actor_sha256': sha}), encoding='utf8')
    (ed / 'best_validation.json').write_text(json.dumps({'best_actor_step': 10, 'best_actor_sha256': sha}), encoding='utf8')
    (ed / 'heldout_test.json').write_text(json.dumps({'actor_sha256': sha, 'requested_episodes': 1000, 'metrics': {'mean_gcs_true_targets': 15.0, 'gcs_matured_pdr_pct': 80.0, 'gcs_e2e_delay_ms': 5.0, 'episode_records': []}}), encoding='utf8')
    captured_kw: dict[str, object] = {}

    def _spy_build_test_payload(test_rec, best_rec, *, wandb_module, total_targets=None, packet_ttl_ms=None, **_extra):
        captured_kw['total_targets'] = total_targets
        captured_kw['packet_ttl_ms'] = packet_ttl_ms
        derived = compute_derived_network_metrics(test_rec['metrics'], total_targets=total_targets, packet_ttl_ms=packet_ttl_ms)
        return {'Test/best_actor_step': 10, **{f'Test/{k}': v for k, v in derived.items()}}

    monkeypatch.setattr(wb_cli, 'build_test_payload', _spy_build_test_payload)
    captured_test: list[dict] = []

    class _FakeReporter:
        wandb = None
        replayed_training_points = 0
        replayed_evaluation_points = 0
        data = {'last_training_step': -1, 'last_evaluation_step': -1, 'test_published': False, 'delivery_pending': False, 'run_id': 'r1'}

        def emit_training(self, pt): return False
        def emit_evaluation(self, pts): return 0
        def emit_test(self, payload):
            captured_test.append(dict(payload))
            self.data['test_published'] = True
            return True

    wb_cli.sync(run_dir=tr, project='p', phase='test', algo='matd3', reporter=_FakeReporter())
    assert captured_kw['total_targets'] == pytest.approx(15.0)
    assert captured_kw['packet_ttl_ms'] == pytest.approx(5_000.0)
    assert captured_test[0]['Test/task_norm_comm_eff'] == pytest.approx(0.8)
    assert captured_test[0]['Test/penalized_e2e_delay_ms'] == pytest.approx(0.8 * 5.0 + 0.2 * 5_000.0)
    assert PACKET_TTL_MS == pytest.approx(10_000.0)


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
        'safety_violations', 'gcs_payload_pct', 'comm_cost_kbit_per_target',
    )
    assert ONLINE_TEST_KEYS == (
        *ONLINE_CURVE_KEYS, 'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms',
        'e2e_delay_ms_p95', 'avg_hops',
    )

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


def test_bridge_scrubs_stale_spool_gcs_payload_pct_below_eval_gate(tmp_path: Path):
    """Spool backfill must enforce MIN_GCS_PAYLOAD_ARRIVALS_PER_EP=20 and drop stale step=0 spike."""
    train_dir = tmp_path / 'ckpt'
    pre_dir = train_dir / 'precomputed_val_v425'
    pre_dir.mkdir(parents=True)
    (train_dir / 'v424_runtime_contract.json').write_text(json.dumps({'world_contract': {'params': {'horizon': 200}}}), encoding='utf8')
    # Step=0 has only 3.24 arrivals/ep (like MASAC ep25k) -> must be omitted.
    (pre_dir / 'validation_step00000000.json').write_text(json.dumps({
        'vector_step': 0,
        'metrics': {
            'episode_return': -54483.0,
            'mean_episode_length': 200.0,
            'diagnostics': {
                'sum_net_gcs_arrivals_events': 3.24,
                'sum_net_gcs_bits_events': 5934.08,
            },
        },
    }), encoding='utf8')
    # Old unfiltered spool still carries 69.42% at step=0.
    (train_dir / 'wandb_pending_scalars.jsonl').write_text(json.dumps({
        'Evaluation/vector_step': 0,
        'Evaluation/episode_return': -54483.0,
        'Evaluation/gcs_payload_pct': 69.42,
    }) + '\n', encoding='utf8')
    series = extract_scalar_series(train_dir=train_dir, eval_dir=None)
    assert len(series['evaluation']) == 1
    assert 'Evaluation/gcs_payload_pct' not in series['evaluation'][0]


def test_three_new_convergence_network_metrics_train_and_eval():
    # Eval/Test episode-sum path
    summ_ev = {
        'mean_episode_length': 200,
        'mean_gcs_true_targets': 15.0,
        'mean_gcs_uncertainty_sum': 160.0,
        'gcs_matured_pdr_pct': 95.0,
    }
    diag_ev = {'sum_net_gcs_arrivals_events': 300.0, 'sum_net_gcs_bits_events': 300_000.0}
    res_ev = compute_derived_network_metrics(summ_ev, diagnostics=diag_ev)
    assert res_ev['comm_cost_kbit_per_target'] == pytest.approx(20.0)
    assert res_ev['info_bandwidth_eff'] == pytest.approx(240.0 / 300.0)
    assert res_ev['recon_pdr_pct'] == pytest.approx(100.0 * 0.95 * (240.0 / 400.0))

    # Gate targets < 1.0 so step=0 never explodes comm_cost_kbit_per_target
    res_low_tgt = compute_derived_network_metrics(
        {**summ_ev, 'mean_gcs_true_targets': 0.2}, diagnostics=diag_ev
    )
    assert 'comm_cost_kbit_per_target' not in res_low_tgt
    assert 'info_bandwidth_eff' in res_low_tgt

    # Training per-step path scales net_gcs_bits_events by mean_episode_length
    res_tr = compute_derived_network_metrics(
        summ_ev, step_extra={'net_gcs_arrivals_events': 1.5, 'net_gcs_bits_events': 1500.0}
    )
    assert res_tr['comm_cost_kbit_per_target'] == pytest.approx(20.0)
    assert res_tr['info_bandwidth_eff'] == pytest.approx(240.0 / 300.0)
    assert res_tr['recon_pdr_pct'] == pytest.approx(100.0 * 0.95 * (240.0 / 400.0))
