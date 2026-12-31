#!/usr/bin/env python3
"""IEEE 2-column curves-only figure generator for UAV V425 evaluation artifacts.

Produces:
  - Fig. 1 (fig1_training_convergence_2x3.pdf): 7.16 x 4.2 in, 2x3 grid with
    6 smooth convergence curves (4 Zhang + GCS Payload Efficiency + Direct ACK PHY Failure).
  - Fig. 2 (fig2_network_cdf_1x2.pdf): 7.16 x 2.5 in, 1x2 Empirical CDF curves
    (zero box plots) for PDR (%) [Better ->] & E2E Delay (ms) [<- Better] + P95/P99 zoom.
  - Table I / II summary CSV & JSON (4+3 metrics + Avg Hops + Radio Energy).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import numbers
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_clean.network_metrics_v425 import compute_derived_network_metrics, load_runtime_contract, resolve_initial_uncertainty, resolve_packet_ttl_ms, resolve_total_targets
from scripts.export_marl_eval import _read_jsonl_any, compute_iqm

IEEE_STYLE_CYCLE = (
    {'color': '#0072B2', 'linestyle': '-'},
    {'color': '#D55E00', 'linestyle': '--'},
    {'color': '#009E73', 'linestyle': '-.'},
    {'color': '#CC79A7', 'linestyle': ':'},
    {'color': '#E69F00', 'linestyle': (0, (3, 1, 1, 1))},
    {'color': '#56B4E9', 'linestyle': (0, (5, 2))},
)

# (agg_key, ep_key, title, ylabel, source_mode, nonneg)
FIG1_PANELS = (
    ('mean_episode_return', 'episode_return', '(a) Episode Return', 'Return', False, False),
    ('mean_gcs_true_targets', 'gcs_true_targets', '(b) Confirmed Targets', 'Targets (of 25)', False, True),
    ('mean_gcs_uncertainty_sum', 'gcs_uncertainty_sum', '(c) Residual Uncertainty', 'Uncertainty Sum', False, True),
    ('mean_safety_uav_step_events', 'safety_uav_step_events', '(d) Safety Violations', 'Violations / Ep', False, True),
    ('gcs_payload_pct', 'gcs_payload_pct', '(e) GCS Payload Efficiency', 'Payload Efficiency (%)', 'derived', True),
    ('comm_cost_kbit_per_target', 'comm_cost_kbit_per_target', '(f) Comm Cost / Target', 'Cost (kbit / Target)', 'derived', True),
)


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _configure_ieee_rc() -> None:
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Liberation Serif', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.0,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8.0,
        'axes.linewidth': 0.7, 'grid.linewidth': 0.45, 'grid.alpha': 0.35,
        'lines.linewidth': 1.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.04,
    })


def ema_smooth(values: np.ndarray, alpha: float) -> np.ndarray:
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f'ema_alpha must be in (0, 1], got {alpha!r}')
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1 or float(alpha) == 1.0:
        return arr.copy()
    a = float(alpha)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, arr.size):
        out[i] = a * arr[i] + (1.0 - a) * out[i - 1]
    return out


def empirical_cdf(values: list[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    xs = np.sort(arr)
    return xs, np.arange(1, xs.size + 1, dtype=np.float64) / float(xs.size)


def _resolve_step_to_episodes_k(eval_dir: Path) -> float:
    c = load_runtime_contract(eval_dir, eval_dir.parent) or {}
    wp = (c.get('world_contract') or {}).get('params') if isinstance(c.get('world_contract'), dict) else {}
    sc = c.get('scenario_contract') if isinstance(c.get('scenario_contract'), dict) else {}
    train_envs = int(c.get('num_envs') or c.get('train_envs') or sc.get('train_envs') or 1024)
    horizon = int(c.get('horizon') or (wp or {}).get('horizon') or sc.get('horizon') or 200)
    return float(train_envs) / float(max(horizon, 1)) / 1000.0


def _load_validation_rows(eval_dir: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl_any(eval_dir / 'validation_snapshots.jsonl')
    if not rows:
        rows = [json.loads(p.read_text(encoding='utf8')) for p in sorted(eval_dir.glob('validation_step*.json'))]
    dedup = {int(r['vector_step']): r for r in rows if 'vector_step' in r}
    return [dedup[k] for k in sorted(dedup)]


def _extract_val_series(eval_dir: Path) -> dict[str, Any]:
    rows, scale_k = _load_validation_rows(eval_dir), _resolve_step_to_episodes_k(eval_dir)
    c = load_runtime_contract(eval_dir, eval_dir.parent)
    kw = dict(total_targets=resolve_total_targets(contract=c), packet_ttl_ms=resolve_packet_ttl_ms(contract=c), initial_uncertainty=resolve_initial_uncertainty(contract=c))
    steps, means, ep_stds, ep_counts = [], {p[0]: [] for p in FIG1_PANELS}, {p[0]: [] for p in FIG1_PANELS}, {p[0]: [] for p in FIG1_PANELS}
    for row in rows:
        m = row.get('metrics', {}) or {}
        diag, recs = m.get('diagnostics', {}) or {}, m.get('episode_records', []) or []
        derived_agg = compute_derived_network_metrics(m, diagnostics=diag, **kw)
        derived_recs = [compute_derived_network_metrics(r, diagnostics=r.get('diagnostics') or {}, **kw) for r in recs]
        steps.append(int(row['vector_step']))
        for agg_key, ep_key, _, _, is_diag, _ in FIG1_PANELS:
            if is_diag == 'derived':
                val = _finite(derived_agg.get(agg_key))
                ep_clean = [fv for dm in derived_recs if (fv := _finite(dm.get(ep_key))) is not None]
            else:
                val = _finite(diag.get(agg_key) if is_diag else m.get(agg_key))
                ep_clean = [
                    fv for r in recs
                    if (fv := _finite((r.get('diagnostics') or {}).get(ep_key) if is_diag else r.get(ep_key))) is not None
                ]
            if val is None and ep_clean and not (is_diag == 'derived' and diag):
                val = float(np.mean(ep_clean))
            means[agg_key].append(float('nan') if val is None else val)
            ep_stds[agg_key].append(float(np.std(ep_clean, ddof=1)) if len(ep_clean) > 1 else 0.0)
            ep_counts[agg_key].append(len(ep_clean))
    return {'steps': steps, 'scale_k': scale_k, 'means': means, 'ep_stds': ep_stds, 'ep_counts': ep_counts}


def _load_test_records(eval_dir: Path) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    test_path = eval_dir / 'heldout_test.json'
    if not test_path.is_file():
        return None, []
    metrics = (json.loads(test_path.read_text(encoding='utf8')).get('metrics') or {})
    return metrics, list(metrics.get('episode_records', []) or [])


def plot_fig1_convergence(
    grouped_runs: dict[str, list[Path]], output_dir: Path, *,
    ema_alpha: float = 0.30, also_png: bool = False, dpi: int = 300,
) -> Path | None:
    if isinstance(ema_alpha, bool) or not math.isfinite(float(ema_alpha)) or not (0.0 < float(ema_alpha) <= 1.0):
        raise ValueError(f'ema_alpha must be in (0, 1], got {ema_alpha!r}')
    _configure_ieee_rc()
    algo_data = {
        label: slist for label, dirs in grouped_runs.items()
        if (slist := [s for d in dirs if (s := _extract_val_series(d))['steps']])
    }
    if not algo_data:
        return None

    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.90), dpi=dpi)
    flat_axes = axes.ravel()
    legend_handles, legend_labels = [], []
    multi_seed_any = any(len(v) > 1 for v in algo_data.values())

    for idx, (label, series_list) in enumerate(algo_data.items()):
        style = IEEE_STYLE_CYCLE[idx % len(IEEE_STYLE_CYCLE)]
        common_steps = sorted(set.intersection(*(set(s['steps']) for s in series_list)))
        if not common_steps:
            common_steps = sorted(set.union(*(set(s['steps']) for s in series_list)))
        step_maps = [{st: i for i, st in enumerate(s['steps'])} for s in series_list]
        x_vals = np.array([float(st) * series_list[0]['scale_k'] for st in common_steps], dtype=np.float64)

        for p_idx, (agg_key, _, _, _, _, nonneg) in enumerate(FIG1_PANELS):
            ax = flat_axes[p_idx]
            mat = np.full((len(series_list), len(common_steps)), np.nan, dtype=np.float64)
            for si, (s, smap) in enumerate(zip(series_list, step_maps)):
                for ci, st in enumerate(common_steps):
                    if st in smap:
                        mat[si, ci] = s['means'][agg_key][smap[st]]
            cnt_all = np.sum(np.isfinite(mat), axis=0)
            valid_mask = cnt_all > 0
            if not np.any(valid_mask):
                continue
            xv, mv, cnt = x_vals[valid_mask], mat[:, valid_mask], cnt_all[valid_mask]
            raw_mean = np.nanmean(mv, axis=0)
            mean_curve = ema_smooth(raw_mean, ema_alpha)
            if mv.shape[0] > 1:
                raw_sd = np.zeros_like(raw_mean)
                multi_col = cnt > 1
                if np.any(multi_col):
                    raw_sd[multi_col] = np.nanstd(mv[:, multi_col], axis=0, ddof=1)
                band = ema_smooth(raw_sd, ema_alpha)
            else:
                s0, smap0 = series_list[0], step_maps[0]
                raw_ep_std = np.array([s0['ep_stds'][agg_key][smap0[st]] for st in common_steps], dtype=np.float64)[valid_mask]
                n_ep = np.array([s0['ep_counts'][agg_key][smap0[st]] for st in common_steps], dtype=np.float64)[valid_mask]
                band = ema_smooth(np.where(n_ep > 1.0, raw_ep_std / np.sqrt(np.maximum(n_ep, 1.0)), 0.0), ema_alpha)

            lower = np.maximum(0.0, mean_curve - band) if nonneg else (mean_curve - band)
            line, = ax.plot(xv, mean_curve, color=style['color'], linestyle=style['linestyle'], label=label, zorder=3)
            ax.fill_between(xv, lower, mean_curve + band, color=style['color'], alpha=0.16, linewidth=0.0, zorder=2)
            if p_idx == 0:
                legend_handles.append(line)
                legend_labels.append(f'{label} (n={len(series_list)} seeds)' if len(series_list) > 1 else label)

    for p_idx, (_, _, title, ylabel, _, nonneg) in enumerate(FIG1_PANELS):
        ax = flat_axes[p_idx]
        ax.set_title(title, pad=4.0, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.set_xlabel(r'Training Episodes ($\times 10^3$)')
        if nonneg:
            ax.set_ylim(bottom=0.0)
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    for ax in flat_axes[len(FIG1_PANELS):]:
        ax.set_visible(False)

    band_note = r'Shaded: $\pm 1\,\mathrm{SD}$ (seeds)' if multi_seed_any else r'Shaded: $\pm 1\,\mathrm{SEM}$ (episodes)'
    if legend_handles:
        fig.legend(
            legend_handles, legend_labels, loc='upper center', ncol=min(len(legend_labels), 4),
            frameon=True, framealpha=0.95, edgecolor='#CCCCCC', fontsize=7.8,
            handlelength=2.2, columnspacing=1.2, bbox_to_anchor=(0.5, 0.995),
        )
    fig.text(
        0.5, 0.005, f'EMA ($\\alpha={ema_alpha:.2f}$) | {band_note} | Fixed 5 Blackout Zones | 25 Targets',
        ha='center', va='bottom', fontsize=7.0, color='#444444',
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.91), w_pad=1.0, h_pad=0.9)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / 'fig1_training_convergence_2x3.pdf'
    fig.savefig(pdf_path, format='pdf')
    if also_png:
        fig.savefig(output_dir / 'fig1_training_convergence_2x3.png', format='png', dpi=dpi)
    plt.close(fig)
    return pdf_path


def plot_fig2_network_cdf(
    grouped_runs: dict[str, list[Path]], output_dir: Path, *,
    also_png: bool = False, dpi: int = 300,
) -> Path | None:
    _configure_ieee_rc()
    pdr_by_algo: dict[str, list[float]] = {}
    delay_by_algo: dict[str, list[float]] = {}
    for label, dirs in grouped_runs.items():
        pdrs, delays = [], []
        for d in dirs:
            _, recs = _load_test_records(d)
            for r in recs:
                if (pv := _finite(r.get('gcs_matured_pdr_pct'))) is not None:
                    pdrs.append(pv)
                if (dv := _finite(r.get('gcs_e2e_delay_ms'))) is not None:
                    delays.append(dv)
        if pdrs:
            pdr_by_algo[label] = pdrs
        if delays:
            delay_by_algo[label] = delays
    all_labels = list(dict.fromkeys([*pdr_by_algo.keys(), *delay_by_algo.keys()]))
    if not all_labels:
        return None

    fig, (ax_pdr, ax_del) = plt.subplots(1, 2, figsize=(7.16, 2.50), dpi=dpi)
    inset = ax_del.inset_axes([0.52, 0.14, 0.44, 0.42]) if delay_by_algo else None
    tail_xs: list[float] = []

    for idx, label in enumerate(all_labels):
        style = IEEE_STYLE_CYCLE[idx % len(IEEE_STYLE_CYCLE)]
        if pdrs := pdr_by_algo.get(label, []):
            xp, yp = empirical_cdf(pdrs)
            ax_pdr.plot(xp, yp, color=style['color'], linestyle=style['linestyle'],
                        label=f'{label} (med {float(np.median(xp)):.1f}%)')
        if (delays := delay_by_algo.get(label, [])) and inset is not None:
            xd, yd = empirical_cdf(delays)
            ax_del.plot(xd, yd, color=style['color'], linestyle=style['linestyle'],
                        label=f'{label} (P95 {float(np.percentile(xd, 95)):.1f} ms)')
            inset.plot(xd, yd, color=style['color'], linestyle=style['linestyle'], linewidth=1.2)
            tail_xs.extend([float(np.percentile(xd, 88)), float(np.percentile(xd, 99.5))])

    for ax, title, xlabel in (
        (ax_pdr, '(a) Empirical CDF of Packet Delivery Ratio', 'PDR (%)'),
        (ax_del, '(b) Empirical CDF of End-to-End Delay', 'E2E Delay (ms)'),
    ):
        ax.set_title(title, pad=4.0, fontweight='bold')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Empirical CDF $F(x)$')
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    badge = dict(boxstyle='round,pad=0.2', fc='#E8F5E9', ec='#A5D6A7', lw=0.6)
    ax_pdr.text(0.97, 0.07, r'Better $\rightarrow$', transform=ax_pdr.transAxes, ha='right', va='bottom', fontsize=7.5, fontweight='bold', color='#1B5E20', bbox=badge)
    ax_del.text(0.04, 0.93, r'$\leftarrow$ Better', transform=ax_del.transAxes, ha='left', va='top', fontsize=7.5, fontweight='bold', color='#1B5E20', bbox=badge)
    if pdr_by_algo:
        ax_pdr.legend(loc='upper left', frameon=True, framealpha=0.92, edgecolor='#CCCCCC', fontsize=7.2)
    if delay_by_algo and inset is not None:
        ax_del.legend(loc='center right', bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.92, edgecolor='#CCCCCC', fontsize=7.2)
        inset.set_ylim(0.90, 1.005)
        if tail_xs:
            lo, hi = min(tail_xs), max(tail_xs)
            pad = max((hi - lo) * 0.08, 0.5)
            inset.set_xlim(max(0.0, lo - pad), hi + pad)
        inset.axhline(0.95, color='#666666', linestyle=':', linewidth=0.8)
        inset.text(0.04, 0.955, 'P95', transform=inset.get_yaxis_transform(), fontsize=6.2, color='#444444')
        inset.set_title('Tail Zoom (P90–P99)', fontsize=6.5, pad=2.0)
        inset.tick_params(labelsize=6.0)
        inset.grid(True, linestyle='--', alpha=0.30)

    fig.tight_layout(w_pad=1.2)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / 'fig2_network_cdf_1x2.pdf'
    fig.savefig(pdf_path, format='pdf')
    if also_png:
        fig.savefig(output_dir / 'fig2_network_cdf_1x2.png', format='png', dpi=dpi)
    plt.close(fig)
    return pdf_path


def _stat(a: np.ndarray, fn: str) -> float | None:
    if a.size == 0:
        return None
    if fn == 'mean': return float(a.mean())
    if fn == 'std': return float(a.std(ddof=1)) if a.size > 1 else 0.0
    if fn == 'ci95': return float(1.96 * a.std(ddof=1) / math.sqrt(a.size)) if a.size > 1 else 0.0
    if fn == 'iqm': return float(compute_iqm(a))
    if fn == 'p95': return float(np.percentile(a, 95))
    return None


def plot_fig3_pareto_and_energy(
    grouped_runs: dict[str, list[Path]], output_dir: Path, *, also_png: bool = False, dpi: int = 300,
) -> Path | None:
    _configure_ieee_rc()
    algo_recs = {lbl: recs for lbl, dirs in grouped_runs.items() if (recs := [r for d in dirs for r in _load_test_records(d)[1]])}
    if not algo_recs:
        return None
    fig, (ax_pdr, ax_dly, ax_nrg) = plt.subplots(1, 3, figsize=(7.16, 2.45), dpi=dpi)
    labels, tx_means, idle_means = [], [], []
    for idx, (label, recs) in enumerate(algo_recs.items()):
        style = IEEE_STYLE_CYCLE[idx % len(IEEE_STYLE_CYCLE)]
        pairs_p = [(t, p) for r in recs if (t := _finite(r.get('gcs_true_targets'))) is not None and (p := _finite(r.get('gcs_matured_pdr_pct'))) is not None]
        pairs_d = [(t, d) for r in recs if (t := _finite(r.get('gcs_true_targets'))) is not None and (d := _finite(r.get('gcs_e2e_delay_ms'))) is not None]
        if pairs_p:
            tp, pp = np.asarray([x[0] for x in pairs_p]), np.asarray([x[1] for x in pairs_p])
            ax_pdr.scatter(tp[::max(1, len(tp) // 250)], pp[::max(1, len(pp) // 250)], s=5, alpha=0.14, color=style['color'], edgecolors='none')
            ax_pdr.errorbar(tp.mean(), pp.mean(), xerr=_stat(tp, 'ci95'), yerr=_stat(pp, 'ci95'), fmt='o', ms=5.5, color=style['color'], capsize=2.5, lw=1.3, label=label, zorder=4)
        if pairs_d:
            td, dd = np.asarray([x[0] for x in pairs_d]), np.asarray([x[1] for x in pairs_d])
            ax_dly.scatter(td[::max(1, len(td) // 250)], dd[::max(1, len(dd) // 250)], s=5, alpha=0.14, color=style['color'], edgecolors='none')
            ax_dly.errorbar(td.mean(), dd.mean(), xerr=_stat(td, 'ci95'), yerr=_stat(dd, 'ci95'), fmt='o', ms=5.5, color=style['color'], capsize=2.5, lw=1.3, label=label, zorder=4)
        tot_e = np.asarray([fv for r in recs if (fv := _finite((r.get('diagnostics') or {}).get('sum_env_radio_energy_j'))) is not None], dtype=np.float64)
        tx_e = np.asarray([fv for r in recs if (fv := _finite((r.get('diagnostics') or {}).get('sum_env_avoidable_radio_j'))) is not None], dtype=np.float64)
        if tot_e.size > 0:
            labels.append(label)
            tx_m = float(tx_e.mean()) if tx_e.size > 0 else 0.0
            tx_means.append(tx_m)
            idle_means.append(max(0.0, float(tot_e.mean()) - tx_m))
    for ax, title, ylabel in ((ax_pdr, '(a) Targets vs. PDR', 'PDR (%)'), (ax_dly, '(b) Targets vs. E2E Delay', 'E2E Delay (ms)')):
        ax.set_title(title, pad=4.0, fontweight='bold')
        ax.set_xlabel('Confirmed Targets (of 25)')
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', frameon=True, framealpha=0.9, edgecolor='#CCCCCC', fontsize=7.0)
    if labels:
        x = np.arange(len(labels))
        ax_nrg.bar(x, idle_means, width=0.52, color='#B0BEC5', label='Idle/RX Baseline')
        ax_nrg.bar(x, tx_means, width=0.52, bottom=idle_means, color='#D55E00', label='Active TX/reTX')
        for xi, im, tm in zip(x, idle_means, tx_means):
            tot = im + tm
            pct = (100.0 * tm / tot) if tot > 0 else 0.0
            ax_nrg.text(xi, tot + max(tot * 0.02, 0.2), f'TX: {tm:.2f} J\n({pct:.1f}%)', ha='center', va='bottom', fontsize=6.5)
        ax_nrg.set_xticks(x, labels)
        ax_nrg.set_ylim(0.0, max(max(im + tm for im, tm in zip(idle_means, tx_means)), 1.0) * 1.24)
        ax_nrg.legend(loc='lower center', frameon=True, framealpha=0.92, edgecolor='#CCCCCC', fontsize=6.8)
    ax_nrg.set_title('(c) Radio Energy Split', pad=4.0, fontweight='bold')
    ax_nrg.set_ylabel('Radio Energy / Ep (J)')
    ax_nrg.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax_nrg.spines['top'].set_visible(False)
    ax_nrg.spines['right'].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / 'fig3_pareto_energy_1x3.pdf'
    fig.savefig(pdf_path, format='pdf')
    if also_png:
        fig.savefig(output_dir / 'fig3_pareto_energy_1x3.png', format='png', dpi=dpi)
    plt.close(fig)
    return pdf_path


def export_table_summary(grouped_runs: dict[str, list[Path]], output_dir: Path) -> Path | None:
    rows: list[dict[str, Any]] = []
    for label, dirs in grouped_runs.items():
        all_recs = [r for d in dirs for r in _load_test_records(d)[1]]
        if not all_recs:
            continue

        def _vals(key: str, *, diag: bool = False, _recs: list[dict[str, Any]] = all_recs) -> np.ndarray:
            return np.asarray([
                fv for r in _recs
                if (fv := _finite((r.get('diagnostics') or {}).get(key) if diag else r.get(key))) is not None
            ], dtype=np.float64)

        ret, tgt, unc = _vals('episode_return'), _vals('gcs_true_targets'), _vals('gcs_uncertainty_sum')
        saf, pdr, dly = _vals('safety_uav_step_events'), _vals('gcs_matured_pdr_pct'), _vals('gcs_e2e_delay_ms')
        ack, nrg, tx_nrg = _vals('sum_net_retry_events', diag=True), _vals('sum_env_radio_energy_j', diag=True), _vals('sum_env_avoidable_radio_j', diag=True)
        nrg_m, tx_m = _stat(nrg, 'mean'), _stat(tx_nrg, 'mean')
        idle_m = max(0.0, nrg_m - tx_m) if (nrg_m is not None and tx_m is not None) else None
        tx_share = (100.0 * tx_m / nrg_m) if (nrg_m and tx_m is not None) else None
        off_tot = rec_tot = 0.0
        for r in all_recs:
            if not r.get('gcs_cohort_matured'):
                continue
            ov, rv = _finite(r.get('gcs_data_offered')), _finite(r.get('gcs_data_received'))
            if ov is not None and rv is not None and ov >= 0.0 and rv >= 0.0:
                off_tot += ov
                rec_tot += rv
        pdr_weighted = (100.0 * rec_tot / off_tot) if off_tot > 0.0 else None

        hops_tot = arr_tot = 0.0
        for r in all_recs:
            dg = r.get('diagnostics') or {}
            hv, av = _finite(dg.get('sum_net_gcs_hops_events')), _finite(dg.get('sum_net_gcs_arrivals_events'))
            if hv is not None and av is not None and av > 0.0:
                hops_tot += hv
                arr_tot += av

        rows.append({
            'algorithm': label, 'n_runs': len(dirs), 'n_test_episodes': len(all_recs),
            'return_mean': _stat(ret, 'mean'), 'return_std': _stat(ret, 'std'), 'return_iqm': _stat(ret, 'iqm'),
            'targets_mean': _stat(tgt, 'mean'), 'targets_std': _stat(tgt, 'std'), 'targets_ci95': _stat(tgt, 'ci95'),
            'uncertainty_mean': _stat(unc, 'mean'), 'uncertainty_std': _stat(unc, 'std'),
            'safety_mean': _stat(saf, 'mean'), 'safety_std': _stat(saf, 'std'),
            'pdr_ep_mean_pct': _stat(pdr, 'mean'), 'pdr_ep_std_pct': _stat(pdr, 'std'), 'pdr_ep_ci95_pct': _stat(pdr, 'ci95'),
            'pdr_weighted_pct': pdr_weighted,
            'e2e_delay_ms_mean': _stat(dly, 'mean'), 'e2e_delay_ms_ci95': _stat(dly, 'ci95'), 'e2e_delay_ms_p95': _stat(dly, 'p95'),
            'ack_failures_mean': _stat(ack, 'mean'),
            'avg_hops_footnote': (hops_tot / arr_tot) if arr_tot > 0.0 else None,
            'radio_energy_j_ablation_mean': nrg_m, 'radio_energy_tx_avoidable_j_mean': tx_m,
            'radio_energy_idle_rx_j_mean': idle_m, 'radio_energy_tx_share_pct': tx_share,
        })
    if not rows:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'table1_summary.csv'
    with csv_path.open('w', newline='', encoding='utf8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / 'table1_summary.json').write_text(json.dumps(rows, indent=2, sort_keys=True), encoding='utf8')
    return csv_path


def parse_run_specs(specs: list[str]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for item in specs:
        if '=' not in item:
            raise ValueError(f'Expected LABEL=EVAL_DIR for --run, got: {item!r}')
        label, raw_path = item.split('=', 1)
        if not (label := label.strip()):
            raise ValueError(f'Empty label in --run {item!r}')
        grouped[label].append(Path(raw_path.strip()))
    return dict(grouped)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True, help='Repeatable LABEL=EVAL_DIR')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ema-alpha', type=float, default=0.30)
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--also-png', action='store_true')
    args = parser.parse_args(argv)
    grouped = parse_run_specs(args.run)
    fig1 = plot_fig1_convergence(grouped, args.output_dir, ema_alpha=args.ema_alpha, also_png=args.also_png, dpi=args.dpi)
    fig2 = plot_fig2_network_cdf(grouped, args.output_dir, also_png=args.also_png, dpi=args.dpi)
    fig3 = plot_fig3_pareto_and_energy(grouped, args.output_dir, also_png=args.also_png, dpi=args.dpi)
    tbl = export_table_summary(grouped, args.output_dir)
    print(json.dumps({
        'status': 'OK',
        'fig1_pdf': str(fig1) if fig1 else None,
        'fig2_pdf': str(fig2) if fig2 else None,
        'fig3_pdf': str(fig3) if fig3 else None,
        'table1_csv': str(tbl) if tbl else None,
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
