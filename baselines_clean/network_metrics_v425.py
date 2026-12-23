"""Passive derived network metrics for Training, Evaluation, and Test W&B logging.

Group 2 (Multi-hop FANET QoS) active set alongside native gcs_matured_pdr_pct
and gcs_e2e_delay_ms: derives avg_hops strictly from existing JSONL/telemetry
fields so historical runs and _verify_aggregates contracts stay 100% compatible.
"""
from __future__ import annotations

import math
from typing import Any

DERIVED_NET_KEYS: tuple[str, ...] = ('avg_hops',)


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
    """Derive avg_hops = total_hops / total_arrivals (exact UavNetSim definition)."""
    del summary
    out: dict[str, float] = {}
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    ext = step_extra if isinstance(step_extra, dict) else {}

    hops = _fin(diag.get('sum_net_gcs_hops_events'))
    arrs = _pos(diag.get('sum_net_gcs_arrivals_events'))
    if hops is None or arrs is None:
        hops = _fin(ext.get('net_gcs_hops_events'))
        arrs = _pos(ext.get('net_gcs_arrivals_events'))
    if hops is not None and arrs is not None and hops >= 0.0:
        out['avg_hops'] = hops / arrs
    return out
