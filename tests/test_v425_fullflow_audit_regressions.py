"""Regression tests for the V425/V426 full-codebase audit fixes."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_c3_1_export_marl_eval_preserves_bits_and_ack_diagnostics(tmp_path: Path):
    from scripts.export_marl_eval import aggregate_training_windows

    rows = [
        {
            'train_outer_step': 10 + i,
            'episode_return': 100.0,
            'episode_length': 200,
            'gcs_true_targets': 15.0,
            'gcs_uncertainty_sum': 160.0,
            'safety_uav_step_events': 0.0,
            'gcs_cohort_matured': True,
            'gcs_data_offered': 100,
            'gcs_data_received': 95,
            'gcs_cohort_valid': True,
            'gcs_data_unique_arrivals': 95,
            'gcs_data_delay_sum_us': 285_000,
            'diagnostics': {
                'sum_net_gcs_hops_events': 190.0,
                'sum_net_gcs_arrivals_events': 95.0,
                'sum_net_gcs_bits_events': 120_000.0,
                'sum_net_ack_phy_ok_events': 90.0,
                'sum_net_ack_phy_fail_events': 10.0,
            },
        }
        for i in range(4)
    ]
    ep_file = tmp_path / 'fig10_training_episodes.jsonl'
    ep_file.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf8')
    windows = aggregate_training_windows(ep_file, window_size=4, output_dir=tmp_path / 'out', total_targets=15.0, packet_ttl_ms=5000.0)
    assert len(windows) == 1
    w = windows[0]
    assert w['mean_episode_length'] == pytest.approx(200.0)
    assert w['gcs_payload_pct'] > 0.0
    assert w['direct_ack_phy_fail_pct'] == pytest.approx(10.0)
    assert w['comm_cost_kbit_per_target'] == pytest.approx((120_000.0 * 4 / 1000.0) / 15.0)
    assert w['info_bandwidth_eff'] > 0.0
    assert w['recon_pdr_pct'] == pytest.approx(95.0 * (240.0 / 400.0))


def test_c3_4_and_c3_5_dynamic_initial_uncertainty_and_horizon_fallback():
    from baselines_clean.network_metrics_v425 import compute_derived_network_metrics, resolve_initial_uncertainty

    c625 = {'world_contract': {'params': {'num_cells': 625}}}
    assert resolve_initial_uncertainty(contract=c625) == pytest.approx(625.0)

    # Training row missing mean_episode_length uses default_episode_length (horizon fallback).
    out = compute_derived_network_metrics(
        {'mean_episode_length': None, 'gcs_confirmed_targets': 10.0, 'gcs_uncertainty_sum': 225.0, 'gcs_matured_pdr_pct': 80.0},
        step_extra={'net_gcs_bits_events': 1500.0, 'net_gcs_arrivals_events': 1.0},
        initial_uncertainty=625.0,
        default_episode_length=200.0,
    )
    assert out['comm_cost_kbit_per_target'] == pytest.approx(30.0)
    assert out['info_bandwidth_eff'] == pytest.approx(400.0 / 300.0)
    assert out['recon_pdr_pct'] == pytest.approx(80.0 * (400.0 / 625.0))

    # Negative payload (corrupted tiny bits < header) must suppress comm_cost and info_bandwidth_eff too.
    bad = compute_derived_network_metrics(
        {'gcs_confirmed_targets': 10.0, 'gcs_uncertainty_sum': 200.0},
        step_extra={'net_gcs_bits_events': 10.0, 'net_gcs_arrivals_events': 1.0},
        default_episode_length=200.0,
    )
    assert 'gcs_payload_pct' not in bad
    assert 'comm_cost_kbit_per_target' not in bad
    assert 'info_bandwidth_eff' not in bad


def test_c3_8_c3_9_c3_10_bridge_strict_horizon_nested_contract_and_spool_guard(tmp_path: Path):
    from scripts.sync_hf_to_wandb_v425 import _backfill_spool_section, extract_scalar_series, push_scalars_to_wandb
    from scripts.plot_ieee_v425_figures import _resolve_step_to_episodes_k

    # C3-9: missing horizon must fail loudly.
    tr_bad = tmp_path / 'no_horizon'
    tr_bad.mkdir()
    (tr_bad / 'training_diagnostics.jsonl').write_text(
        json.dumps({'point': {'Training/vector_step': 1}}) + '\n', encoding='utf8',
    )
    with pytest.raises(ValueError, match='horizon'):
        extract_scalar_series(tr_bad, None)

    with pytest.raises(ValueError, match='horizon'):
        push_scalars_to_wandb(
            {'meta': {}, 'training': [{'Training/vector_step': 1, 'Training/episode_return': 1.0}], 'evaluation': [], 'test': None},
            project='p', entity='e', algo='matd3', run_name='r',
            wandb_module=SimpleNamespace(
                Settings=lambda **kw: kw,
                init=lambda **kw: SimpleNamespace(define_metric=lambda *a, **k: None, log=lambda *a, **k: None, finish=lambda: None, id='1', url='u'),
            ),
        )

    # C3-10: nested world_contract.params.horizon resolves cleanly in both bridge and plots.
    tr_ok = tmp_path / 'nested_contract'
    tr_ok.mkdir()
    (tr_ok / 'v424_runtime_contract.json').write_text(
        json.dumps({'world_contract': {'params': {'horizon': 250, 'num_cells': 400}}, 'scenario_contract': {'train_envs': 512}}),
        encoding='utf8',
    )
    series = extract_scalar_series(tr_ok, None)
    assert series['meta']['horizon'] == 250
    assert series['meta']['train_envs'] == 512
    assert _resolve_step_to_episodes_k(tr_ok) == pytest.approx(512.0 / 250.0 / 1000.0)

    # C3-8: spool backfill must NOT pop gcs_payload_pct when only arrivals (without bits) is present.
    merged = {'Evaluation/gcs_payload_pct': 77.5, 'Evaluation/sum_net_gcs_arrivals_events': 50.0}
    out = _backfill_spool_section(dict(merged), {}, 'Evaluation/', 15.0, 5000.0, 400.0)
    assert out['Evaluation/gcs_payload_pct'] == pytest.approx(77.5)


def test_c1_2_c1_15_c1_16_artifact_sync_ordering_missing_shard_and_traversal(tmp_path: Path, monkeypatch):
    from baselines_clean.hf_artifact_sync_v425 import (
        _resolve_hf_token, _restore_jsonl_from_zst_archives, _safe_dest_path, upload_run_artifacts_v425,
    )

    # C1-4: fallback to HUGGINGFACE_HUB_TOKEN.
    monkeypatch.delenv('HF_TOKEN', raising=False)
    monkeypatch.setenv('HUGGINGFACE_HUB_TOKEN', 'dummy-env-val')
    assert _resolve_hf_token(None) == 'dummy-env-val'

    # C1-16: block path traversal.
    with pytest.raises(ValueError, match='Unsafe relative path'):
        _safe_dest_path(tmp_path.resolve(), '../escape.pt')

    # C1-15: missing archive shard must raise instead of producing truncated JSONL.
    arch = tmp_path / 'training_diagnostics.jsonl.shards'
    arch.mkdir()
    (arch / 'index.json').write_text(json.dumps({'shards': [{'file': 'part_000.jsonl.zst', 'compression': 'zstd'}]}), encoding='utf8')
    with pytest.raises(FileNotFoundError, match='Missing 1 archive shard'):
        _restore_jsonl_from_zst_archives(tmp_path)

    # C1-2: when >32 files are pending, session.pt + LATEST_SESSION.json must be in the LAST commit batch.
    run_dir = tmp_path / 'run_order'
    bank = run_dir / 'actor_bank'
    bank.mkdir(parents=True)
    for i in range(35):
        (bank / f'z_actor_{i:02d}.pt').write_bytes(b'x')
    (run_dir / 'session.pt').write_bytes(b'session_bytes')
    batches: list[list[str]] = []

    class FakeApi:
        def repo_info(self, **kw):
            return SimpleNamespace(private=False)
        def create_commit(self, **kw):
            batches.append([op.path_in_repo for op in kw['operations']])
            return SimpleNamespace(oid='oid123')

    upload_run_artifacts_v425(run_dir, repo_id='org/repo', prefix='runs/test_run/ckpt', visibility='public', include_session=True, api=FakeApi())
    assert len(batches) == 2
    assert not any(p.endswith('session.pt') or p.endswith('LATEST_SESSION.json') for p in batches[0])
    assert any(p.endswith('session.pt') for p in batches[-1])
    assert any(p.endswith('LATEST_SESSION.json') for p in batches[-1])


def test_c2_5_c2_7_c2_8_masac_load_validation_counterfactual_and_stagger_guard(tmp_path: Path):
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32, MASACConfig
    from baselines_clean.stagger_reset_v425 import stagger_active_diag_mask, stagger_reset_mask

    # C2-8: phases > horizon must not raise ZeroDivisionError.
    assert stagger_reset_mask(1, num_envs=4, horizon=2, phases=4, done=torch.zeros(4, dtype=torch.bool)) is None
    assert stagger_active_diag_mask(1, num_envs=4, horizon=2, phases=4, device=torch.device('cpu')) is None

    # C2-5: MASAC.load(load_optimizers=True) rejects reward_scale mismatch.
    cfg1 = MASACConfig(num_agents=2, obs_dim=8, cont_dim=2, disc_dim=0, hidden_dims=(16, 16), reward_scale=1.0)
    cfg2 = MASACConfig(num_agents=2, obs_dim=8, cont_dim=2, disc_dim=0, hidden_dims=(16, 16), reward_scale=2.0)
    m1 = CanonicalMASACFP32(cfg1, device='cpu')
    m2 = CanonicalMASACFP32(cfg2, device='cpu')
    ckpt = tmp_path / 'masac.pt'
    m1.save(ckpt)
    with pytest.raises(ValueError, match='reward_scale mismatch'):
        m2.load(ckpt, load_optimizers=True)
    # Weights-only transfer still succeeds.
    m2.load(ckpt, load_optimizers=False)


def test_c1_8_c1_9_cli_validation_hardening():
    from scripts.presets.selected_v424 import main

    # C1-8: NaN --w-aoi-v426 rejected.
    with pytest.raises(SystemExit):
        main(['train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
              '--checkpoint-dir', '/tmp/x', '--outer-steps', '1', '--w-aoi-v426', 'nan'])

    # C1-9: negative --session-checkpoint-every in evaluate rejected; --hf-sync-artifacts without repo rejected.
    with pytest.raises(SystemExit):
        main(['evaluate', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
              '--bank-dir', '/tmp/b', '--output-dir', '/tmp/o', '--session-checkpoint-every', '-1'])
    with pytest.raises(SystemExit):
        main(['train', '--algo', 'matd3', '--profile', 'smoke', '--device', 'cpu',
              '--checkpoint-dir', '/tmp/x', '--outer-steps', '1', '--hf-sync-artifacts'])
