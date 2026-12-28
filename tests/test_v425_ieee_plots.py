"""Unit tests for IEEE 2-column curves-only V425 plotting pipeline."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from scripts.plot_ieee_v425_figures import (
    ema_smooth,
    empirical_cdf,
    export_table_summary,
    main as plot_main,
    parse_run_specs,
    plot_fig1_convergence,
    plot_fig2_network_cdf,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_eval_dir(
    base: Path, *, offset: float, seed: int, steps: tuple[int, ...] = (50, 100, 150, 200, 250), n_val_ep: int = 10
) -> Path:
    rng = np.random.default_rng(seed)
    base.mkdir(parents=True, exist_ok=True)
    (base / 'v424_runtime_contract.json').write_text(
        json.dumps({'num_envs': 1024, 'horizon': 200, 'algo': 'matd3'}),
        encoding='utf8',
    )
    val_lines = []
    for step in steps:
        recs = []
        for i in range(n_val_ep):
            ret = offset + step * 0.5 + float(rng.normal(0.0, 2.0))
            recs.append({
                'world_id': i,
                'episode_return': ret,
                'gcs_true_targets': min(25.0, 8.0 + step * 0.04 + offset * 0.02),
                'gcs_uncertainty_sum': max(5.0, 220.0 - step * 0.4 - offset * 0.1),
                'safety_uav_step_events': max(0.0, 4.0 - step * 0.01),
                'gcs_matured_pdr_pct': min(100.0, 72.0 + step * 0.06 + offset * 0.05),
                'gcs_e2e_delay_ms': max(5.0, 55.0 - step * 0.08 - offset * 0.05),
                'diagnostics': {
                    'sum_net_retry_events': max(0.0, 40.0 - step * 0.08 - offset * 0.05),
                    'sum_env_radio_energy_j': 12.5,
                    'sum_net_gcs_hops_events': 180.0,
                    'sum_net_gcs_arrivals_events': 100.0,
                    'sum_net_gcs_bits_events': 100.0 * (560.0 + 64.0 * (4.0 + step * 0.02)),
                    'sum_net_ack_phy_ok_events': 930.0 + step * 0.1,
                    'sum_net_ack_phy_fail_events': max(5.0, 70.0 - step * 0.1),
                },
            })
        val_lines.append(json.dumps({
            'vector_step': step,
            'metrics': {
                'mean_episode_return': float(np.mean([r['episode_return'] for r in recs])),
                'mean_gcs_true_targets': float(np.mean([r['gcs_true_targets'] for r in recs])),
                'mean_gcs_uncertainty_sum': float(np.mean([r['gcs_uncertainty_sum'] for r in recs])),
                'mean_safety_uav_step_events': float(np.mean([r['safety_uav_step_events'] for r in recs])),
                'diagnostics': {
                    'sum_net_retry_events': float(np.mean([r['diagnostics']['sum_net_retry_events'] for r in recs])),
                    'sum_net_gcs_arrivals_events': float(np.mean([r['diagnostics']['sum_net_gcs_arrivals_events'] for r in recs])),
                    'sum_net_gcs_bits_events': float(np.mean([r['diagnostics']['sum_net_gcs_bits_events'] for r in recs])),
                    'sum_net_ack_phy_ok_events': float(np.mean([r['diagnostics']['sum_net_ack_phy_ok_events'] for r in recs])),
                    'sum_net_ack_phy_fail_events': float(np.mean([r['diagnostics']['sum_net_ack_phy_fail_events'] for r in recs])),
                },
                'episode_records': recs,
            },
        }))
    (base / 'validation_snapshots.jsonl').write_text('\n'.join(val_lines) + '\n', encoding='utf8')

    test_recs = []
    for i in range(60):
        pdr = float(np.clip(80.0 + offset * 0.15 + rng.normal(0.0, 4.0), 0.0, 100.0))
        dly = float(max(2.0, 35.0 - offset * 0.1 + rng.exponential(8.0)))
        test_recs.append({
            'world_id': i,
            'episode_return': 200.0 + offset + float(rng.normal(0.0, 5.0)),
            'gcs_true_targets': 18.0,
            'gcs_uncertainty_sum': 95.0,
            'safety_uav_step_events': 0.5,
            'gcs_cohort_matured': True,
            'gcs_data_offered': 100,
            'gcs_data_received': int(round(pdr)),
            'gcs_matured_pdr_pct': pdr,
            'gcs_e2e_delay_ms': dly,
            'diagnostics': {
                'sum_net_retry_events': 14.0,
                'sum_env_radio_energy_j': 11.2,
                'sum_env_avoidable_radio_j': 1.2,
                'sum_net_gcs_hops_events': 195.0,
                'sum_net_gcs_arrivals_events': 100.0,
            },
        })
    (base / 'heldout_test.json').write_text(
        json.dumps({'requested_episodes': len(test_recs), 'metrics': {'episode_records': test_recs}}),
        encoding='utf8',
    )
    return base


def test_script_respects_500_line_policy():
    from scripts.plot_ieee_v425_figures import FIG1_PANELS
    lines = (REPO_ROOT / 'scripts' / 'plot_ieee_v425_figures.py').read_text(encoding='utf8').splitlines()
    assert len(lines) <= 500
    assert len(FIG1_PANELS) == 6
    assert [p[0] for p in FIG1_PANELS[-2:]] == ['gcs_payload_pct', 'direct_ack_phy_fail_pct']


def test_ema_and_empirical_cdf_invariants():
    xs, ys = empirical_cdf([30.0, 10.0, float('nan'), 20.0])
    assert xs.tolist() == [10.0, 20.0, 30.0]
    assert np.allclose(ys, [1 / 3, 2 / 3, 1.0])
    raw = np.array([1.0, 5.0, 9.0])
    assert np.allclose(ema_smooth(raw, 1.0), raw)
    assert np.allclose(ema_smooth(raw, 0.5), [1.0, 3.0, 6.0])
    for bad in (0.0, -0.1, 1.5, 5.0, float('nan')):
        with pytest.raises(ValueError):
            ema_smooth(raw, bad)


def test_parse_run_specs_groups_multiseed_runs():
    grouped = parse_run_specs(['MATD3=/a/s1', 'MATD3=/a/s2', 'MASAC=/b/s1'])
    assert list(grouped.keys()) == ['MATD3', 'MASAC']
    assert len(grouped['MATD3']) == 2
    with pytest.raises(ValueError):
        parse_run_specs(['invalid_without_equals'])


def test_ieee_figures_zero_warnings_and_summary_export(tmp_path: Path):
    d_matd3_s1 = _write_synthetic_eval_dir(tmp_path / 'matd3_s44', offset=20.0, seed=44)
    d_matd3_s2 = _write_synthetic_eval_dir(tmp_path / 'matd3_s45', offset=22.0, seed=45)
    d_masac_s1 = _write_synthetic_eval_dir(tmp_path / 'masac_s44', offset=10.0, seed=44, n_val_ep=4)
    out = tmp_path / 'ieee_out'

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        rc = plot_main([
            '--run', f'MATD3={d_matd3_s1}',
            '--run', f'MATD3={d_matd3_s2}',
            '--run', f'MASAC={d_masac_s1}',
            '--output-dir', str(out),
            '--also-png',
        ])
    assert rc == 0
    layout_warnings = [w for w in caught if 'tight_layout' in str(w.message)]
    assert layout_warnings == []

    for name in (
        'fig1_training_convergence_2x3.pdf',
        'fig1_training_convergence_2x3.png',
        'fig2_network_cdf_1x2.pdf',
        'fig2_network_cdf_1x2.png',
        'fig3_pareto_energy_1x3.pdf',
        'fig3_pareto_energy_1x3.png',
        'table1_summary.csv',
        'table1_summary.json',
    ):
        p = out / name
        assert p.is_file() and p.stat().st_size > 500, name

    summary = json.loads((out / 'table1_summary.json').read_text(encoding='utf8'))
    assert len(summary) == 2
    matd3_row = next(r for r in summary if r['algorithm'] == 'MATD3')
    assert matd3_row['n_runs'] == 2
    assert matd3_row['n_test_episodes'] == 120
    assert abs(matd3_row['avg_hops_footnote'] - 1.95) < 1e-6
    assert abs(matd3_row['radio_energy_j_ablation_mean'] - 11.2) < 1e-6
    assert abs(matd3_row['radio_energy_tx_avoidable_j_mean'] - 1.2) < 1e-6
    assert abs(matd3_row['radio_energy_idle_rx_j_mean'] - 10.0) < 1e-6
    assert matd3_row['pdr_weighted_pct'] is not None


def test_edge_cases_missing_diagnostics_zero_arrivals_and_disjoint_steps(tmp_path: Path):
    d1 = _write_synthetic_eval_dir(tmp_path / 's1', offset=10.0, seed=1, steps=(50, 100), n_val_ep=4)
    d2 = _write_synthetic_eval_dir(tmp_path / 's2', offset=12.0, seed=2, steps=(150, 200), n_val_ep=4)
    # Overwrite heldout_test with missing diagnostics & None delays
    (d1 / 'heldout_test.json').write_text(
        json.dumps({
            'requested_episodes': 2,
            'metrics': {
                'episode_records': [
                    {
                        'episode_return': 10.0,
                        'gcs_true_targets': 5.0,
                        'gcs_uncertainty_sum': 100.0,
                        'safety_uav_step_events': 0.0,
                        'gcs_matured_pdr_pct': 85.0,
                        'gcs_e2e_delay_ms': None,
                        'diagnostics': {'sum_net_gcs_arrivals_events': 0.0},
                    }
                ]
            },
        }),
        encoding='utf8',
    )
    out = tmp_path / 'edge_out'
    assert plot_fig1_convergence({'MATD3': [d1, d2]}, out) is not None
    assert plot_fig2_network_cdf({'MATD3': [d1]}, out) is not None
    tbl = export_table_summary({'MATD3': [d1]}, out)
    assert tbl is not None
    rows = json.loads((out / 'table1_summary.json').read_text(encoding='utf8'))
    assert rows[0]['avg_hops_footnote'] is None
    assert rows[0]['e2e_delay_ms_mean'] is None


def test_wandb_v425_training_episodes_and_cdf_line_plots(tmp_path):
    from types import SimpleNamespace
    from baselines_clean.v419_wandb_three_sections import (
        WANDB_ESSENTIAL_KEYS, evaluation_points,
    )
    from baselines_clean.wandb_curves_v425 import (
        build_test_cdf_charts, compute_training_episodes, extract_test_cdf_points,
    )

    assert compute_training_episodes(5050, 1024, 200) == pytest.approx(25856.0)
    assert 'Test/cdf_pdr_pct' in WANDB_ESSENTIAL_KEYS
    assert 'Test/cdf_e2e_delay_ms' in WANDB_ESSENTIAL_KEYS
    assert 'Evaluation/gcs_matured_pdr_pct' in WANDB_ESSENTIAL_KEYS and 'Evaluation/gcs_e2e_delay_ms' in WANDB_ESSENTIAL_KEYS
    assert 'Test/pdr_weighted_pct' in WANDB_ESSENTIAL_KEYS and 'Test/e2e_delay_ms_p95' in WANDB_ESSENTIAL_KEYS
    for aux in ('ack_failures', 'packet_drops', 'avg_hops', 'radio_energy_j', 'mean_aoi_s', 'goodput_kbps'):
        assert f'Evaluation/{aux}' not in WANDB_ESSENTIAL_KEYS

    recs = [
        {'gcs_matured_pdr_pct': 90.0 + i * 0.5, 'gcs_e2e_delay_ms': 2.5 + i * 0.1,
         'gcs_cohort_matured': True, 'gcs_data_offered': 10.0, 'gcs_data_received': 9.0,
         'diagnostics': {'sum_net_retry_events': 4.0, 'sum_net_gcs_hops_events': 18.0, 'sum_net_gcs_arrivals_events': 9.0}}
        for i in range(20)
    ]
    cdf_pts = extract_test_cdf_points(recs)
    assert len(cdf_pts['pdr_pct']) == 20 and cdf_pts['pdr_pct'][-1][1] == pytest.approx(1.0)
    assert len(cdf_pts['e2e_delay_ms']) == 20 and cdf_pts['e2e_delay_ms'][0][1] == pytest.approx(0.05)

    line_calls = []
    fake_wb = SimpleNamespace(
        Settings=lambda **kw: kw,
        Table=lambda data, columns: {'data': data, 'columns': columns},
        plot=SimpleNamespace(line=lambda tbl, x, y, title='': line_calls.append((x, y, title)) or {'kind': 'line', 'x': x, 'y': y}),
    )
    from baselines_clean.wandb_curves_v425 import extract_test_percentile_rows
    assert build_test_cdf_charts(cdf_pts, wandb_module=fake_wb) == {}
    pct_rows = extract_test_percentile_rows(recs)
    assert len(pct_rows) == 101 and pct_rows[0]['test_percentile'] == 0.0 and pct_rows[-1]['test_percentile'] == 100.0
    assert 'Test/cdf_pdr_pct' in pct_rows[50] and 'Test/cdf_e2e_delay_ms' in pct_rows[50]

    ev = evaluation_points([{'vector_step': 10, 'metrics': {
        'mean_episode_return': -1764.0, 'mean_gcs_true_targets': 16.6,
        'mean_gcs_uncertainty_sum': 148.8, 'mean_safety_uav_step_events': 288.0,
        'diagnostics': {'sum_net_retry_events': 12.5},
    }}])
    assert ev[0]['Evaluation/ack_failures'] == pytest.approx(12.5)
