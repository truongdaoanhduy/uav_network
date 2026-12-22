"""Passive derived network metrics for Training, Evaluation, and Test W&B logging.

Computed strictly from existing JSONL/telemetry fields so historical runs and
_verify_aggregates contracts remain 100% backward-compatible.
"""
from __future__ import annotations

import math
from typing import Any

DERIVED_NET_KEYS: tuple[str, ...] = (
    'comm_eff_targets_per_100pkt',
    'comm_eff_unc_red_per_kb',
    'avg_hops',
    'mean_aoi',
    'traffic_offered_pkts',
    'gcs_sync_rate_pct',
)


def _pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _fin(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def compute_derived_network_metrics(
    summary: dict[str, Any],
    *,
    diagnostics: dict[str, Any] | None = None,
    step_extra: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Derive passive network efficiency, traffic, hop, AoI, and sync metrics."""
    out: dict[str, float] = {}
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    ext = step_extra if isinstance(step_extra, dict) else {}

    tp = _fin(summary.get('mean_gcs_true_targets'))
    unc = _fin(summary.get('mean_gcs_uncertainty_sum'))

    # Prefer all-episode sum_net_gcs_offered_events (matches completed_episodes
    # denominator of mean_gcs_true_targets); fall back to matured cohort mean
    # for Training windows where episode diagnostics are not aggregated.
    offered_per_ep = _pos(diag.get('sum_net_gcs_offered_events'))
    if offered_per_ep is None:
        m_eps = _pos(summary.get('matured_valid_episodes'))
        m_off = _pos(summary.get('matured_valid_offered'))
        if m_off is not None and m_eps is not None:
            offered_per_ep = m_off / m_eps
    if offered_per_ep is not None:
        out['traffic_offered_pkts'] = offered_per_ep
        if tp is not None and tp >= 0.0:
            out['comm_eff_targets_per_100pkt'] = 100.0 * tp / offered_per_ep

    hops = _fin(diag.get('sum_net_gcs_hops_events'))
    arrs = _pos(diag.get('sum_net_gcs_arrivals_events'))
    if hops is None or arrs is None:
        hops = _fin(ext.get('net_gcs_hops_events'))
        arrs = _pos(ext.get('net_gcs_arrivals_events'))
    if hops is not None and arrs is not None and hops >= 0.0:
        out['avg_hops'] = hops / arrs

    aoi = _fin(diag.get('mean_step_env_aoi'))
    if aoi is None:
        aoi = _fin(ext.get('env_aoi'))
    if aoi is not None and aoi >= 0.0:
        out['mean_aoi'] = aoi

    bits = _pos(diag.get('sum_net_gcs_bits_events'))
    if bits is None:
        step_bits = _pos(ext.get('net_gcs_bits_events'))
        ep_len = _pos(summary.get('mean_episode_length'))
        if step_bits is not None and ep_len is not None:
            bits = step_bits * ep_len
    if bits is not None and unc is not None:
        kb = bits / 8000.0
        if kb > 0.0:
            out['comm_eff_unc_red_per_kb'] = max(0.0, 400.0 - unc) / kb

    # Use terminal-only local/GCS belief counts (never step_extra, which zeroes
    # non-terminal envs and would dilute local_gcs_target_gap).
    local_tp = _pos(diag.get('final_local_any_uav_true_targets'))
    if tp is not None and tp >= 0.0:
        if local_tp is not None:
            out['gcs_sync_rate_pct'] = min(100.0, 100.0 * tp / local_tp)
        else:
            gap = _fin(diag.get('final_local_gcs_target_gap'))
            if gap is not None:
                denom = tp + max(0.0, gap)
                if denom > 0.0:
                    out['gcs_sync_rate_pct'] = min(100.0, 100.0 * tp / denom)
    return out
