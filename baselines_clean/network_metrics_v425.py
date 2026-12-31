"""Passive derived network metrics for Training, Evaluation, and Test W&B logging.

Group 2 (Multi-hop FANET QoS) active set alongside native gcs_matured_pdr_pct
and gcs_e2e_delay_ms, plus payload share, payload rate and direct ACK PHY failure rate:
  1. avg_hops = total_hops / total_arrivals (exact UavNetSim definition).
  2. task_norm_comm_eff = (PDR / 100) * (confirmed_targets / total_targets),
     monotonically rising mission-normalized communication efficiency.
  3. penalized_e2e_delay_ms = p * D_delivered + (1 - p) * tau_timeout
     (TORP, Zhou et al., IEEE TVT 2024, Sec. IV-E), where tau_timeout is
     V425's exact UavNetSim packet_lifetime_us in milliseconds (10,000 ms,
     matching upstream UavNetSim-v1 utils/config.py PACKET_LIFETIME = 10*1e6).
  4. Post-takeoff steady-state window (t in (t_ss, T], where t_ss is derived
     from launch-ring kinematics / default 15 s and T = horizon * dt_s;
     Balaguer et al., IROS 2025 / TARRAQ 2022 / Bashir 2023): ss_gcs_pdr_pct,
     ss_gcs_e2e_delay_ms, ss_avg_hops, and ss_penalized_e2e_delay_ms derived
     from passive per-step counters.

All metrics are derived strictly from existing JSONL/telemetry fields so
historical runs and _verify_aggregates contracts stay 100% compatible.
"""
from __future__ import annotations

import json
import math
import numbers
from pathlib import Path
from typing import Any

# Fallback defaults when scenario/runtime contract metadata is absent
# (e.g., historical logs predating v424_runtime_contract.json).
TOTAL_TARGETS: float = 25.0
STEADY_STATE_START_S: float = 15.0
STEADY_STATE_MARGIN_FACTOR: float = 1.4
_UNSET: Any = object()

_SS_DIAG_KEYS: tuple[str, ...] = (
    'sum_net_ss_gcs_offered_events',
    'sum_net_ss_gcs_received_events',
    'sum_net_ss_gcs_arrivals_events',
    'sum_net_ss_gcs_delay_us_events',
    'sum_net_ss_gcs_hops_events',
)


def _pos(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) and f > 0.0 else None


def _nonneg(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, numbers.Real):
        return None
    try:
        f = float(val)
    except OverflowError:
        return None
    return f if math.isfinite(f) and f >= 0.0 else None


def _resolve_packet_ttl_ms() -> float:
    """Resolve UavNetSim packet_lifetime_us in ms without requiring torch/warp."""
    try:
        from zhang_xue.communication.uavnetsim_borrowed_v311 import (
            SOURCE as UAVNETSIM_BORROWED_CONSTANTS,
        )
        raw = _pos(UAVNETSIM_BORROWED_CONSTANTS['packet_lifetime_us'])
        if raw is not None:
            return raw / 1000.0
    except Exception:
        pass
    return 10_000.0


PACKET_TTL_MS: float = _resolve_packet_ttl_ms()


def _get_field(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


RUNTIME_CONTRACT_FILENAMES: tuple[str, ...] = (
    'v425_runtime_contract.json',
    'v424_runtime_contract.json',
)


def load_runtime_contract(*dirs: Path | None) -> dict[str, Any] | None:
    """Load runtime contract JSON (V425 or V424) from the first directory that contains it."""
    for d in dirs:
        if d is None:
            continue
        base = Path(d)
        for fname in RUNTIME_CONTRACT_FILENAMES:
            p = base / fname
            if p.is_file():
                try:
                    data = json.loads(p.read_text(encoding='utf8'))
                    if isinstance(data, dict):
                        return data
                except Exception:
                    continue
    return None


def resolve_total_targets(
    contract: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    *,
    world: Any = None,
    fallback: float = TOTAL_TARGETS,
) -> float:
    """Resolve scenario target count from world, summary, or runtime contract, with fallback."""
    if world is not None:
        wparams = getattr(world, 'params', None)
        for obj in (wparams, world):
            if obj is not None:
                v = _pos(getattr(obj, 'num_targets', None))
                if v is not None:
                    return v
    if isinstance(summary, dict):
        for k in ('num_targets', 'total_targets', 'target_count'):
            v = _pos(summary.get(k))
            if v is not None:
                return v
    if isinstance(contract, dict):
        candidates = (
            contract.get('world_contract', {}).get('params') if isinstance(contract.get('world_contract'), dict) else None,
            contract.get('scenario_contract') if isinstance(contract.get('scenario_contract'), dict) else None,
            contract.get('params') if isinstance(contract.get('params'), dict) else None,
            contract,
        )
        for src in candidates:
            if not isinstance(src, dict):
                continue
            for k in ('num_targets', 'total_targets', 'target_count'):
                v = _pos(src.get(k))
                if v is not None:
                    return v
    return fallback


def resolve_initial_uncertainty(contract: dict[str, Any] | None = None, summary: dict[str, Any] | None = None, *, world: Any = None, fallback: float | None = None) -> float:
    if world is not None:
        for obj in (getattr(world, 'params', None), world):
            if obj is not None:
                for k in ('initial_uncertainty_sum', 'num_cells'):
                    if (v := _pos(getattr(obj, k, None))) is not None: return v
                if (gx := _pos(getattr(obj, 'grid_x', None))) and (gy := _pos(getattr(obj, 'grid_y', None))): return gx * gy
    c = contract if isinstance(contract, dict) else {}
    wp = c.get('world_contract', {}).get('params') if isinstance(c.get('world_contract'), dict) else None
    for src in (summary, wp, c.get('scenario_contract'), c.get('params'), c):
        if isinstance(src, dict):
            for k in ('initial_uncertainty_sum', 'num_cells'):
                if (v := _pos(src.get(k))) is not None: return v
            if (gx := _pos(src.get('grid_x'))) and (gy := _pos(src.get('grid_y'))): return gx * gy
    return INITIAL_UNCERTAINTY_SUM if fallback is None else fallback


def resolve_packet_ttl_ms(
    contract: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    *,
    world: Any = None,
    fallback: float = PACKET_TTL_MS,
) -> float:
    """Resolve packet TTL (ms) from world/summary/contract or UavNetSim constant."""
    if world is not None:
        wparams = getattr(world, 'params', None)
        for obj in (wparams, world):
            if obj is not None:
                ms = _pos(getattr(obj, 'packet_ttl_ms', None))
                if ms is not None:
                    return ms
                us = _pos(getattr(obj, 'packet_lifetime_us', None))
                if us is not None:
                    return us / 1000.0
    sources: list[dict[str, Any]] = []
    if isinstance(summary, dict):
        sources.append(summary)
    if isinstance(contract, dict):
        wc = contract.get('world_contract')
        if isinstance(wc, dict) and isinstance(wc.get('params'), dict):
            sources.append(wc['params'])
        if isinstance(contract.get('scenario_contract'), dict):
            sources.append(contract['scenario_contract'])
        if isinstance(contract.get('params'), dict):
            sources.append(contract['params'])
        sources.append(contract)
    for src in sources:
        ms = _pos(src.get('packet_ttl_ms'))
        if ms is not None:
            return ms
        us = _pos(src.get('packet_lifetime_us'))
        if us is not None:
            return us / 1000.0
    return fallback


def resolve_steady_state_start_s(
    params: Any = None,
    *,
    margin_factor: float = STEADY_STATE_MARGIN_FACTOR,
    fallback: float = STEADY_STATE_START_S,
) -> float:
    """Resolve post-takeoff steady-state start time (s) from scenario kinematics."""
    explicit = _nonneg(_get_field(params, 'steady_state_start_s'))
    if explicit is not None:
        return explicit
    r = _nonneg(_get_field(params, 'launch_radius_m'))
    if r == 0.0:
        return 0.0
    v_max = _pos(_get_field(params, 'v_max_mps'))
    a_max = _pos(_get_field(params, 'a_max_mps2'))
    mf = _pos(margin_factor)
    if r is not None and v_max is not None and a_max is not None and mf is not None:
        d_acc = (v_max * v_max) / (2.0 * a_max)
        if r <= d_acc:
            t_clear = math.sqrt(2.0 * r / a_max)
        else:
            t_clear = (v_max / a_max) + (r - d_acc) / v_max
        return float(math.ceil(t_clear * mf))
    return fallback

# Passive counters for local replay and export. Online history is narrower.
WANDB_NET_KEYS = (
    'gcs_payload_pct', 'direct_ack_phy_fail_pct', 'gcs_payload_bps',
    'comm_cost_kbit_per_target', 'info_bandwidth_eff', 'recon_pdr_pct',
)

# Use the same phase-specific allowlist for live runs, retries and HF replay.
_TASK_KEYS = ('episode_return', 'gcs_confirmed_targets', 'gcs_uncertainty_sum', 'safety_violations')
ONLINE_CURVE_KEYS = (
    *_TASK_KEYS, 'gcs_payload_pct', 'comm_cost_kbit_per_target',
)
ONLINE_TEST_KEYS = (
    *ONLINE_CURVE_KEYS, 'gcs_matured_pdr_pct', 'gcs_e2e_delay_ms',
    'e2e_delay_ms_p95', 'avg_hops',
)
_ONLINE_KEYS = frozenset(
    {'Training/vector_step', 'Evaluation/vector_step', 'Test/best_actor_step',
     'Training/actor_loss', 'Training/critic_loss'}
    | {section + '/' + key for section in ('Training', 'Evaluation') for key in ONLINE_CURVE_KEYS}
    | {'Test/' + key for key in ONLINE_TEST_KEYS}
)


def online_history(point: dict) -> dict:
    """Filter before logging. The caller adds env_step and training_episodes."""
    return {k: v for k, v in point.items() if k in _ONLINE_KEYS}


try:
    from zhang_xue.communication.common import APP_HEADER_B, LOWER_HEADERS_B
except ModuleNotFoundError:  # Lightweight HF replay without the simulator package.
    APP_HEADER_B, LOWER_HEADERS_B = 12, 58


# Gate tiny-sample payload ratios (e.g., step=0 random init with ~3 pkts/ep).
MIN_GCS_PAYLOAD_ARRIVALS_PER_EP = 20.0
MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP = 0.1
INITIAL_UNCERTAINTY_SUM = 400.0
MIN_CONFIRMED_TARGETS_FOR_COST = 1.0


def _delivery_scalars(
    summary: dict[str, Any], diag: dict[str, Any], extra: dict[str, Any],
) -> dict[str, float]:
    """V425 APP profile, 1 s ticks. Ratios of totals, never averages of ratios.

    Training uses per-world-step means. Evaluation/Test use mean episode sums
    over the same worlds, including packets received before cutoff even when
    other packets are pending. Duplicate DATA is excluded in mac_delivery_v383.
    Payload counts wire entries, not necessarily novel map evidence.
    """
    out: dict[str, float] = {}
    # Do not splice a partial evaluation aggregate with training counters.
    source, prefix = (diag, 'sum_net_') if diag else (extra, 'net_')

    def counter(name: str) -> float | None:
        return _nonneg(source.get(prefix + name + '_events'))

    ok, fail = counter('ack_phy_ok'), counter('ack_phy_fail')
    if ok is not None and fail is not None and _pos(ok + fail):
        out['direct_ack_phy_fail_pct'] = 100.0 * (fail / (ok + fail))

    bits, arrivals = counter('gcs_bits'), counter('gcs_arrivals')
    if bits is None or arrivals is None or (arrivals == 0) != (bits == 0):
        return out
    profile = summary.get('data_frame_profile', 'uavnetsim_plus_ds_app')
    if profile not in ('uavnetsim_header', 'uavnetsim_plus_ds_app', 'v300_legacy'):
        return out
    header_bits = 8 * (LOWER_HEADERS_B + (0 if profile == 'uavnetsim_header' else APP_HEADER_B))
    payload = bits - header_bits * arrivals
    if payload < 0:
        return out
    min_arrivals = MIN_GCS_PAYLOAD_ARRIVALS_PER_EP if diag else MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP
    if bits > 0 and arrivals >= min_arrivals:
        out['gcs_payload_pct'] = 100.0 * (payload / bits)

    steps = (_pos(summary.get('mean_episode_length')) or _pos(summary.get('episode_length'))) if diag else 1.0
    dt = _pos(summary.get('dt_s', 1.0))
    if steps and dt and _pos(steps * dt):
        rate = _nonneg(payload / (steps * dt))
        if rate is not None:
            out['gcs_payload_bps'] = rate
    return out


DERIVED_NET_KEYS: tuple[str, ...] = (
    'avg_hops',
    'task_norm_comm_eff',
    'penalized_e2e_delay_ms',
    'ss_gcs_pdr_pct',
    'ss_gcs_e2e_delay_ms',
    'ss_avg_hops',
    'ss_penalized_e2e_delay_ms',
    *WANDB_NET_KEYS,
)


def _resolve_summary_scalar(
    summ: dict[str, Any],
    ext: dict[str, Any],
    summ_keys: tuple[str, ...],
    ext_key: str,
) -> float | None:
    """Resolve a scalar from summary first (without mixing with step_extra if summary owns the key)."""
    if any(k in summ for k in summ_keys):
        for k in summ_keys:
            v = _nonneg(summ.get(k))
            if v is not None:
                return v
        return None
    return _nonneg(ext.get(ext_key))


def _pick_pair(
    diag: dict[str, Any],
    ext: dict[str, Any],
    num_diag_key: str,
    den_diag_key: str,
    num_ext_key: str,
    den_ext_key: str,
    *,
    force_diag: bool = False,
) -> tuple[float | None, float | None]:
    """Resolve a (numerator, denominator) counter pair from a single coherent source dict."""
    if force_diag or num_diag_key in diag or den_diag_key in diag:
        return _nonneg(diag.get(num_diag_key)), _pos(diag.get(den_diag_key))
    return _nonneg(ext.get(num_ext_key)), _pos(ext.get(den_ext_key))


def compute_derived_network_metrics(
    summary: dict[str, Any],
    *, diagnostics: dict[str, Any] | None = None, step_extra: dict[str, Any] | None = None,
    total_targets: Any = _UNSET, packet_ttl_ms: Any = _UNSET,
    initial_uncertainty: Any = _UNSET, default_episode_length: float | None = None,
) -> dict[str, float]:
    """Derive Group-2 Q1 FANET metrics from summary, diagnostics, and step_extra."""
    out: dict[str, float] = {}
    summ = summary if isinstance(summary, dict) else {}
    diag = diagnostics if isinstance(diagnostics, dict) else {}
    ext = step_extra if isinstance(step_extra, dict) else {}

    resolved_targets = (
        resolve_total_targets(summary=summ) if total_targets is _UNSET else total_targets
    )
    resolved_ttl_ms = (
        resolve_packet_ttl_ms(summary=summ) if packet_ttl_ms is _UNSET else packet_ttl_ms
    )
    resolved_init_u = resolve_initial_uncertainty(summary=summ) if initial_uncertainty is _UNSET else initial_uncertainty
    valid_targets, valid_ttl_ms, valid_init_u = _pos(resolved_targets), _pos(resolved_ttl_ms), _pos(resolved_init_u)

    out.update(_delivery_scalars(summ, diag, ext))

    # 1) Full-episode average hop count (exact UavNetSim definition).
    hops, arrs = _pick_pair(
        diag, ext,
        'sum_net_gcs_hops_events', 'sum_net_gcs_arrivals_events',
        'net_gcs_hops_events', 'net_gcs_arrivals_events',
    )
    if hops is not None and arrs is not None:
        out['avg_hops'] = hops / arrs

    # 2) Task-Normalized Comm Efficiency & TORP Timeout-Penalized E2E Delay.
    pdr_pct = _resolve_summary_scalar(
        summ, ext,
        ('mean_gcs_matured_pdr_pct', 'gcs_matured_pdr_pct'),
        'gcs_matured_pdr_pct',
    )
    targets = _resolve_summary_scalar(
        summ, ext,
        ('mean_gcs_true_targets', 'gcs_true_targets', 'gcs_confirmed_targets'),
        'gcs_confirmed_targets',
    )
    uncertainty = _resolve_summary_scalar(
        summ, ext,
        ('mean_gcs_uncertainty_sum', 'gcs_uncertainty_sum'),
        'gcs_uncertainty_sum',
    )
    delay_ms = _resolve_summary_scalar(
        summ, ext,
        ('mean_gcs_e2e_delay_ms', 'gcs_e2e_delay_ms'),
        'gcs_e2e_delay_ms',
    )

    p: float | None = None
    if pdr_pct is not None and pdr_pct <= 100.0 + 1e-6:
        p = min(1.0, max(0.0, pdr_pct / 100.0))

    if (
        p is not None
        and targets is not None
        and valid_targets is not None
        and targets <= valid_targets + 1e-6
    ):
        cov = min(1.0, max(0.0, targets / valid_targets))
        out['task_norm_comm_eff'] = p * cov

    # 2b) Convergence-oriented FANET coupled metrics (unified across Train/Eval/Test).
    if diag:
        ep_bits = _nonneg(diag.get('sum_net_gcs_bits_events'))
        arr_chk = _nonneg(diag.get('sum_net_gcs_arrivals_events'))
        min_arr = MIN_GCS_PAYLOAD_ARRIVALS_PER_EP
    else:
        sb = _nonneg(ext.get('net_gcs_bits_events'))
        ep_len = _pos(summ.get('mean_episode_length')) or _pos(summ.get('episode_length')) or _pos(default_episode_length)
        ep_bits = sb * ep_len if sb is not None and ep_len is not None else None
        arr_chk = _nonneg(ext.get('net_gcs_arrivals_events'))
        min_arr = MIN_GCS_PAYLOAD_ARRIVALS_PER_STEP
    kbit = ep_bits / 1000.0 if ep_bits is not None and ep_bits > 0.0 else None
    arr_ok = arr_chk is not None and arr_chk >= min_arr and ('gcs_payload_pct' in out)
    if kbit is not None and arr_ok and targets is not None and targets >= MIN_CONFIRMED_TARGETS_FOR_COST:
        out['comm_cost_kbit_per_target'] = kbit / targets
    if valid_init_u is not None and uncertainty is not None and uncertainty <= valid_init_u + 1e-6:
        delta_u = max(0.0, valid_init_u - uncertainty)
        if kbit is not None and arr_ok:
            out['info_bandwidth_eff'] = delta_u / kbit
        if p is not None:
            out['recon_pdr_pct'] = 100.0 * p * (delta_u / valid_init_u)

    if p is not None and valid_ttl_ms is not None:
        if p == 0.0:
            out['penalized_e2e_delay_ms'] = valid_ttl_ms
        elif delay_ms is not None:
            out['penalized_e2e_delay_ms'] = p * delay_ms + (1.0 - p) * valid_ttl_ms

    # 3) Post-takeoff steady-state window (t in (t_ss, T]).
    use_diag_ss = any(k in diag for k in _SS_DIAG_KEYS)
    ss_rec, ss_off = _pick_pair(
        diag, ext,
        'sum_net_ss_gcs_received_events', 'sum_net_ss_gcs_offered_events',
        'net_ss_gcs_received_events', 'net_ss_gcs_offered_events',
        force_diag=use_diag_ss,
    )
    ss_delay_us, ss_arr_delay = _pick_pair(
        diag, ext,
        'sum_net_ss_gcs_delay_us_events', 'sum_net_ss_gcs_arrivals_events',
        'net_ss_gcs_delay_us_events', 'net_ss_gcs_arrivals_events',
        force_diag=use_diag_ss,
    )
    ss_hops, ss_arr_hops = _pick_pair(
        diag, ext,
        'sum_net_ss_gcs_hops_events', 'sum_net_ss_gcs_arrivals_events',
        'net_ss_gcs_hops_events', 'net_ss_gcs_arrivals_events',
        force_diag=use_diag_ss,
    )

    p_ss: float | None = None
    if ss_rec is not None and ss_off is not None:
        # Clamp at 1.0 to guard against packets offered just before t=t_ss
        # arriving across the window boundary at t>t_ss.
        p_ss = min(1.0, max(0.0, ss_rec / ss_off))
        out['ss_gcs_pdr_pct'] = 100.0 * p_ss

    ss_delay_ms: float | None = None
    if ss_delay_us is not None and ss_arr_delay is not None:
        ss_delay_ms = ss_delay_us / (1000.0 * ss_arr_delay)
        out['ss_gcs_e2e_delay_ms'] = ss_delay_ms

    if ss_hops is not None and ss_arr_hops is not None:
        out['ss_avg_hops'] = ss_hops / ss_arr_hops

    if p_ss is not None and valid_ttl_ms is not None:
        if p_ss == 0.0:
            out['ss_penalized_e2e_delay_ms'] = valid_ttl_ms
        elif ss_delay_ms is not None:
            out['ss_penalized_e2e_delay_ms'] = (
                p_ss * ss_delay_ms + (1.0 - p_ss) * valid_ttl_ms
            )

    return out
