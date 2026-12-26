"""V425 W&B curve helpers: training_episodes X-axis and Empirical CDF line plots."""
from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def compute_training_episodes(vector_step: int, train_envs: int, horizon: int) -> float:
    """Convert outer vector_step to cumulative training episodes."""
    return float(int(vector_step) * int(train_envs)) / float(max(int(horizon), 1))


def extract_ack_failures(metrics: dict[str, Any], diagnostics: dict[str, Any] | None = None) -> float | None:
    """Extract mean MAC/PHY ACK failures (sum_net_retry_events) per episode."""
    diag = diagnostics if diagnostics is not None else (metrics.get('diagnostics') or {})
    val = _finite(diag.get('sum_net_retry_events'))
    if val is not None:
        return val
    recs = metrics.get('episode_records') or []
    vals = [
        fv for r in recs
        if (fv := _finite((r.get('diagnostics') or {}).get('sum_net_retry_events'))) is not None
    ]
    return float(np.mean(vals)) if vals else None


def compute_empirical_cdf_points(values: list[float] | np.ndarray, *, max_points: int = 200) -> list[list[float]]:
    """Return sorted [x, F(x)] pairs for a smooth Empirical CDF line plot (0% box plots)."""
    arr = np.asarray([fv for v in values if (fv := _finite(v)) is not None], dtype=np.float64)
    if arr.size == 0:
        return []
    xs = np.sort(arr)
    ys = np.arange(1, xs.size + 1, dtype=np.float64) / float(xs.size)
    if xs.size <= max_points:
        return [[round(float(x), 6), round(float(y), 6)] for x, y in zip(xs, ys)]
    idx = np.unique(np.concatenate([
        np.linspace(0, xs.size - 1, max_points - 4, dtype=int),
        np.array([0, int(0.90 * (xs.size - 1)), int(0.95 * (xs.size - 1)), int(0.99 * (xs.size - 1)), xs.size - 1]),
    ]))
    idx = np.clip(idx, 0, xs.size - 1)
    return [[round(float(xs[i]), 6), round(float(ys[i]), 6)] for i in idx]


def extract_test_cdf_points(episode_records: list[dict[str, Any]], *, max_points: int = 200) -> dict[str, list[list[float]]]:
    """Compute compact [x, F(x)] CDF curves for PDR (%) and E2E Delay (ms) from held-out records."""
    pdrs = [fv for r in episode_records if (fv := _finite(r.get('gcs_matured_pdr_pct'))) is not None]
    delays = [fv for r in episode_records if (fv := _finite(r.get('gcs_e2e_delay_ms'))) is not None]
    out: dict[str, list[list[float]]] = {}
    if pdrs:
        out['pdr_pct'] = compute_empirical_cdf_points(pdrs, max_points=max_points)
    if delays:
        out['e2e_delay_ms'] = compute_empirical_cdf_points(delays, max_points=max_points)
    return out


def build_test_cdf_charts(cdf_points: dict[str, list[list[float]]], *, wandb_module: Any) -> dict[str, Any]:
    """Build W&B line-plot Empirical CDF charts (no histograms, no box plots)."""
    if wandb_module is None or not hasattr(wandb_module, 'Table'):
        return {}
    plot_ns = getattr(wandb_module, 'plot', None)
    line_fn = getattr(plot_ns, 'line', None) if plot_ns is not None else None
    if line_fn is None:
        return {}
    charts: dict[str, Any] = {}
    specs = (
        ('pdr_pct', 'Test/pdr_cdf_curve', 'Empirical CDF of Packet Delivery Ratio (%)'),
        ('e2e_delay_ms', 'Test/e2e_delay_cdf_curve', 'Empirical CDF of End-to-End Delay (ms)'),
    )
    for col, key, title in specs:
        pts = cdf_points.get(col)
        if pts:
            tbl = wandb_module.Table(data=pts, columns=[col, 'cdf'])
            charts[key] = line_fn(tbl, col, 'cdf', title=title)
    return charts


def compute_test_table1_scalars(metrics: dict[str, Any], episode_records: list[dict[str, Any]]) -> dict[str, float]:
    """Compute Table I summary scalars (weighted PDR, P95 delay, avg hops, radio energy, ACK failures)."""
    out: dict[str, float] = {}
    ack = extract_ack_failures(metrics)
    if ack is not None:
        out['ack_failures'] = ack
    if not episode_records:
        return out
    off_tot = sum(float(r.get('gcs_data_offered') or 0.0) for r in episode_records if r.get('gcs_cohort_matured'))
    rec_tot = sum(float(r.get('gcs_data_received') or 0.0) for r in episode_records if r.get('gcs_cohort_matured'))
    if off_tot > 0.0:
        out['pdr_weighted_pct'] = float(100.0 * rec_tot / off_tot)
    delays = [fv for r in episode_records if (fv := _finite(r.get('gcs_e2e_delay_ms'))) is not None]
    if delays:
        out['e2e_delay_ms_p95'] = float(np.percentile(np.asarray(delays, dtype=np.float64), 95))
    hops_tot = arr_tot = 0.0
    energies: list[float] = []
    for r in episode_records:
        dg = r.get('diagnostics') or {}
        hv, av = _finite(dg.get('sum_net_gcs_hops_events')), _finite(dg.get('sum_net_gcs_arrivals_events'))
        if hv is not None and av is not None and av > 0.0:
            hops_tot += hv
            arr_tot += av
        if (ev := _finite(dg.get('sum_env_radio_energy_j'))) is not None:
            energies.append(ev)
    if arr_tot > 0.0:
        out['avg_hops'] = float(hops_tot / arr_tot)
    if energies:
        out['radio_energy_j'] = float(np.mean(energies))
    return out
