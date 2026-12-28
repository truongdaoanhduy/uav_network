"""V425 W&B curve helpers: pure-scalar training_episodes & test_percentile native curves."""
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


def _nonneg(val: Any) -> float | None:
    f = _finite(val)
    return f if (f is not None and f >= 0.0) else None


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


def extract_eval_network_scalars(
    metrics: dict[str, Any],
    diagnostics: dict[str, Any] | None = None,
    *,
    horizon: int = 200,
    dt_s: float = 1.0,
) -> dict[str, float]:
    """Extract pure-scalar FANET network metrics (CSMA/CA + DSDV) for Evaluation/Test curves."""
    out: dict[str, float] = {}
    diag = diagnostics if diagnostics is not None else (metrics.get('diagnostics') or {})
    ack = extract_ack_failures(metrics, diagnostics=diag)
    if ack is not None:
        out['ack_failures'] = ack
    drops = _finite(diag.get('sum_net_drop_events'))
    if drops is not None:
        out['packet_drops'] = drops
    hops = _finite(diag.get('sum_net_gcs_hops_events'))
    arrs = _finite(diag.get('sum_net_gcs_arrivals_events'))
    if hops is not None and arrs is not None and arrs > 0.0:
        out['avg_hops'] = float(hops / arrs)
    radio_j = _finite(diag.get('sum_env_radio_energy_j'))
    if radio_j is not None:
        out['radio_energy_j'] = radio_j
    step_dt = float(dt_s) if _nonneg(dt_s) and float(dt_s) > 0.0 else 1.0
    aoi = _nonneg(diag.get('mean_step_env_aoi'))
    if aoi is not None:
        out['mean_aoi_s'] = float(aoi * step_dt)
    bits = _nonneg(diag.get('sum_net_gcs_bits_events'))
    if bits is not None:
        ep_len = _nonneg(metrics.get('mean_episode_length')) or float(max(int(horizon), 1))
        if ep_len > 0.0:
            out['goodput_kbps'] = float(bits / (1000.0 * ep_len * step_dt))
    return out


def extract_train_network_scalars(
    step_extra: dict[str, Any] | None,
    *,
    horizon: int = 200,
    dt_s: float = 1.0,
) -> dict[str, float]:
    """Extract per-episode-scale FANET network scalars for Training/* curves from step diagnostics."""
    if not step_extra:
        return {}
    h = float(max(int(horizon), 1))
    step_dt = float(dt_s) if _nonneg(dt_s) and float(dt_s) > 0.0 else 1.0
    out: dict[str, float] = {}
    if (v := _finite(step_extra.get('net_retry_events'))) is not None:
        out['ack_failures'] = v * h
    if (v := _finite(step_extra.get('net_drop_events'))) is not None:
        out['packet_drops'] = v * h
    if (v := _finite(step_extra.get('avg_hops'))) is not None:
        out['avg_hops'] = v
    else:
        hv, av = _finite(step_extra.get('net_gcs_hops_events')), _finite(step_extra.get('net_gcs_arrivals_events'))
        if hv is not None and av is not None and av > 0.0:
            out['avg_hops'] = float(hv / av)
    if (v := _finite(step_extra.get('env_radio_energy_j'))) is not None:
        out['radio_energy_j'] = v * h
    if (v := _nonneg(step_extra.get('env_aoi'))) is not None:
        out['mean_aoi_s'] = float(v * step_dt)
    if (v := _nonneg(step_extra.get('net_gcs_bits_events'))) is not None:
        out['goodput_kbps'] = float(v / (1000.0 * step_dt))
    return out


def compute_empirical_cdf_points(values: list[float] | np.ndarray, *, max_points: int = 200) -> list[list[float]]:
    """Return sorted [x, F(x)] pairs for a smooth Empirical CDF curve."""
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


def extract_test_percentile_rows(episode_records: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Return 101 pure-scalar rows (test_percentile=0..100) for native W&B line plots (0 Tables)."""
    pdrs = np.asarray([fv for r in episode_records if (fv := _finite(r.get('gcs_matured_pdr_pct'))) is not None], dtype=np.float64)
    delays = np.asarray([fv for r in episode_records if (fv := _finite(r.get('gcs_e2e_delay_ms'))) is not None], dtype=np.float64)
    if pdrs.size == 0 and delays.size == 0:
        return []
    pcts = np.arange(0, 101, dtype=np.float64)
    pdr_q = np.percentile(pdrs, pcts) if pdrs.size else None
    del_q = np.percentile(delays, pcts) if delays.size else None
    rows: list[dict[str, float]] = []
    for i, p in enumerate(pcts):
        row: dict[str, float] = {'test_percentile': float(p)}
        if pdr_q is not None:
            row['Test/cdf_pdr_pct'] = round(float(pdr_q[i]), 6)
        if del_q is not None:
            row['Test/cdf_e2e_delay_ms'] = round(float(del_q[i]), 6)
        rows.append(row)
    return rows


def build_test_cdf_charts(cdf_points: dict[str, list[list[float]]], *, wandb_module: Any = None) -> dict[str, Any]:
    """Deprecated Table/Vega builder retained as no-op (V425 uses pure-scalar native line plots)."""
    return {}


def compute_test_table1_scalars(
    metrics: dict[str, Any],
    episode_records: list[dict[str, Any]],
    *,
    horizon: int = 200,
    dt_s: float = 1.0,
) -> dict[str, float]:
    """Compute held-out test scalars (weighted PDR, P95 delay/AoI, goodput, avg hops, energy, drops, ACK failures)."""
    step_dt = float(dt_s) if _nonneg(dt_s) and float(dt_s) > 0.0 else 1.0
    out = extract_eval_network_scalars(metrics, horizon=horizon, dt_s=step_dt)
    if not episode_records:
        return out
    off_tot = rec_tot = 0.0
    for r in episode_records:
        if not r.get('gcs_cohort_matured'):
            continue
        ov, rv = _nonneg(r.get('gcs_data_offered')), _nonneg(r.get('gcs_data_received'))
        if ov is not None and rv is not None:
            off_tot += ov
            rec_tot += rv
    if off_tot > 0.0:
        out['pdr_weighted_pct'] = float(100.0 * rec_tot / off_tot)
    delays = [fv for r in episode_records if (fv := _finite(r.get('gcs_e2e_delay_ms'))) is not None]
    if delays:
        out['e2e_delay_ms_p95'] = float(np.percentile(np.asarray(delays, dtype=np.float64), 95))
    hops_tot = arr_tot = 0.0
    energies: list[float] = []
    drops: list[float] = []
    aois: list[float] = []
    goodputs: list[float] = []
    default_ep_len = _nonneg(metrics.get('mean_episode_length')) or float(max(int(horizon), 1))
    for r in episode_records:
        dg = r.get('diagnostics') or {}
        hv, av = _finite(dg.get('sum_net_gcs_hops_events')), _finite(dg.get('sum_net_gcs_arrivals_events'))
        if hv is not None and av is not None and av > 0.0:
            hops_tot += hv
            arr_tot += av
        if (ev := _finite(dg.get('sum_env_radio_energy_j'))) is not None:
            energies.append(ev)
        if (dv := _finite(dg.get('sum_net_drop_events'))) is not None:
            drops.append(dv)
        if (av_aoi := _nonneg(dg.get('mean_step_env_aoi'))) is not None:
            aois.append(float(av_aoi * step_dt))
        if (bv := _nonneg(dg.get('sum_net_gcs_bits_events'))) is not None:
            ep_len = _nonneg(r.get('episode_length')) or default_ep_len
            if ep_len > 0.0:
                goodputs.append(float(bv / (1000.0 * ep_len * step_dt)))
    if arr_tot > 0.0:
        out['avg_hops'] = float(hops_tot / arr_tot)
    if energies:
        out['radio_energy_j'] = float(np.mean(energies))
    if drops and 'packet_drops' not in out:
        out['packet_drops'] = float(np.mean(drops))
    if aois:
        if 'mean_aoi_s' not in out:
            out['mean_aoi_s'] = float(np.mean(aois))
        out['p95_aoi_s'] = float(np.percentile(np.asarray(aois, dtype=np.float64), 95))
    if goodputs and 'goodput_kbps' not in out:
        out['goodput_kbps'] = float(np.mean(goodputs))
    return out
