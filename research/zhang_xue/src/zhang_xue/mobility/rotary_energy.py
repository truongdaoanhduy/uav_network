"""Rotary-wing propulsion, avionics, and transmitter energy accounting."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ZengBatteryConfig:
    """Rotary-wing propulsion model (Zeng, Xu & Zhang, IEEE TWC 2019, Eq. 12).

    v5.7 adds optional acceleration thrust-tilt and kinetic energy terms (m=2.0 kg, eta_prop=0.70).
    """
    p0_w: float = 79.86
    pi_w: float = 88.63
    u_tip_mps: float = 120.0
    v0_mps: float = 4.03
    d0: float = 0.6
    rho: float = 1.225
    s: float = 0.05
    area_m2: float = 0.503
    avionics_w: float = 15.0
    rf_tx_pa_w: float = 3.0
    e_max_j: float = 180_000.0  # 50 Wh usable (legacy v5.4 default; v5.7 mission-matched uses 270 kJ)
    uav_mass_kg: float = 2.0
    prop_efficiency: float = 0.70
    gravity_mps2: float = 9.81


_DEFAULT_ZENG_CFG = ZengBatteryConfig()


def zeng_propulsion_power_w(v_mps: float, cfg: ZengBatteryConfig = _DEFAULT_ZENG_CFG) -> float:
    """Steady-level propulsion power P(V) in Watts with stable reciprocal induced term."""
    v = max(0.0, float(v_mps))
    p_blade = cfg.p0_w * (1.0 + 3.0 * (v * v) / (cfg.u_tip_mps * cfg.u_tip_mps))
    x = (v * v) / (2.0 * cfg.v0_mps * cfg.v0_mps)
    # Reciprocal identity: sqrt(1 + x^2) - x = 1 / (sqrt(1 + x^2) + x) avoids cancellation at high V
    ind_inner = 1.0 / (math.hypot(1.0, x) + x)
    p_ind = cfg.pi_w * math.sqrt(ind_inner)
    p_par = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * (v ** 3)
    return p_blade + p_ind + p_par


def _worst_case_radio_step_j(
    dt_s: float, tx_power_w: float, *,
    radio_listen_power_w: float = 0.0,
    ack_sidecar_slots: int = 0, ack_max_power_w: float = 0.0,
    radio_power_w: float | None = None,
) -> float:
    """Conservative per-step PA + optional concurrent ACK sidecars + listen/RX."""
    if not (math.isfinite(dt_s) and dt_s > 0):
        raise ValueError('radio reserve dt_s must be finite and positive')
    if not (math.isfinite(tx_power_w) and tx_power_w >= 0.):
        raise ValueError('radio reserve tx_power_w must be finite nonnegative')
    if not (math.isfinite(radio_listen_power_w) and radio_listen_power_w >= 0.):
        raise ValueError('radio_listen_power_w must be finite nonnegative')
    if type(ack_sidecar_slots) is not int or ack_sidecar_slots < 0:
        raise ValueError('ack_sidecar_slots must be a nonnegative int')
    if ack_sidecar_slots and not (math.isfinite(ack_max_power_w) and ack_max_power_w >= 0.):
        raise ValueError('ack_max_power_w must be finite nonnegative')
    if radio_power_w is not None:
        if type(radio_power_w) not in (int,float) or not math.isfinite(radio_power_w) or radio_power_w<0.:
            raise ValueError('radio_power_w must be finite nonnegative')
        return dt_s*float(radio_power_w)
    pa = rf_pa_dc_power_w(tx_power_w)
    ack = ack_sidecar_slots * rf_pa_dc_power_w(ack_max_power_w)
    return dt_s * (pa + ack + radio_listen_power_w)


def steady_full_step_reserve_j(
    v_max_mps: float, dt_s: float, tx_power_w: float,
    cfg: ZengBatteryConfig = _DEFAULT_ZENG_CFG, *,
    radio_listen_power_w: float = 0.0, ack_sidecar_slots: int = 0,
    ack_max_power_w: float = 0.0, radio_power_w: float | None = None,
) -> float:
    """Maximum steady flight power on [0,vmax], plus worst-case radio loads.

    For positive Zeng coefficients P'(v)/v is increasing: the profile and
    parasite terms increase, while the magnitude of the induced term falls.
    Thus P has no interior maximum; one of the endpoints bounds the curve.
    Summing separate maxima includes mutually exclusive induced/drag loads.
    """
    v = float(v_max_mps)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError('steady reserve v_max_mps must be finite and nonnegative')
    p_max = max(zeng_propulsion_power_w(0.0, cfg), zeng_propulsion_power_w(v, cfg))
    return dt_s * (p_max + cfg.avionics_w) + _worst_case_radio_step_j(
        dt_s, tx_power_w, radio_listen_power_w=radio_listen_power_w,
        ack_sidecar_slots=ack_sidecar_slots, ack_max_power_w=ack_max_power_w,
        radio_power_w=radio_power_w)



def accel_full_step_reserve_v393_j(
    v_max_mps:float, a_max_mps2:float, dt_s:float, tx_power_w:float,
    cfg:ZengBatteryConfig=_DEFAULT_ZENG_CFG, *,
    radio_listen_power_w: float = 0.0, ack_sidecar_slots: int = 0,
    ack_max_power_w: float = 0.0, radio_power_w: float | None = None,
)->float:
    """Conservative 1-second reserve bound for V393 acceleration-aware flight.

    With |v_new|,|v_prev| <= vmax and |delta_v| <= amax*dt,
    induced <= Pi*kappa**1.5; positive delta KE <= m*vmax*amax*dt,
    additionally <= m*vmax^2/2. This is deliberately conservative.
    """
    vmax=float(v_max_mps);amax=float(a_max_mps2);dt=float(dt_s)
    if not (math.isfinite(vmax) and math.isfinite(amax) and math.isfinite(dt)
            and vmax>=0. and amax>=0. and dt>0.):
        raise ValueError('V393 energy reserve requires finite positive geometry/time')
    kappa=math.hypot(1.,amax/cfg.gravity_mps2)
    blade=cfg.p0_w*(1.+3.*(vmax/cfg.u_tip_mps)**2)
    induced=cfg.pi_w*kappa**1.5
    parasite=.5*cfg.d0*cfg.rho*cfg.s*cfg.area_m2*vmax**3
    kinetic=min(cfg.uav_mass_kg*vmax*amax*dt,
                .5*cfg.uav_mass_kg*vmax*vmax)/(cfg.prop_efficiency*dt)
    return dt*(blade+induced+parasite+kinetic+cfg.avionics_w) + _worst_case_radio_step_j(
        dt, tx_power_w, radio_listen_power_w=radio_listen_power_w,
        ack_sidecar_slots=ack_sidecar_slots, ack_max_power_w=ack_max_power_w,
        radio_power_w=radio_power_w)


def zeng_propulsion_power_with_accel_w(
    v_prev_xy: Sequence[float],
    v_new_xy: Sequence[float],
    dt_s: float = 1.0,
    cfg: ZengBatteryConfig = _DEFAULT_ZENG_CFG,
) -> float:
    """Zeng 2019 propulsion power augmented with horizontal acceleration thrust-tilt & kinetic delta."""
    vp = np.asarray(v_prev_xy, dtype=np.float64)
    vn = np.asarray(v_new_xy, dtype=np.float64)
    dt = max(1e-6, float(dt_s))
    v_prev = float(np.linalg.norm(vp))
    v_new = float(np.linalg.norm(vn))
    v_avg = 0.5 * (v_prev + v_new)
    a_norm = float(np.linalg.norm(vn - vp)) / dt

    p_blade = cfg.p0_w * (1.0 + 3.0 * (v_avg * v_avg) / (cfg.u_tip_mps * cfg.u_tip_mps))
    x = (v_avg * v_avg) / (2.0 * cfg.v0_mps * cfg.v0_mps)
    # V122 C83: exact Zeng et al. (IEEE TWC 2019, Appendix A Eq. 69) induced power:
    # P_ind = P_i * kappa * sqrt(sqrt(kappa^2 + x^2) - x) = P_i * kappa * sqrt(kappa^2 / (hypot(kappa, x) + x)).
    kappa = math.hypot(1.0, a_norm / cfg.gravity_mps2)
    ind_inner = (kappa * kappa) / (math.hypot(kappa, x) + x)
    p_ind = cfg.pi_w * kappa * math.sqrt(ind_inner)
    p_par = 0.5 * cfg.d0 * cfg.rho * cfg.s * cfg.area_m2 * (v_avg ** 3)
    delta_ke = max(0.0, 0.5 * cfg.uav_mass_kg * (v_new * v_new - v_prev * v_prev))
    p_acc = delta_ke / (max(1e-3, cfg.prop_efficiency) * dt)
    return p_blade + p_ind + p_par + p_acc


def uav_step_energy_j(
    actual_speed_mps: float,
    own_tx_airtime_s: float,
    dt_s: float = 1.0,
    cfg: ZengBatteryConfig = _DEFAULT_ZENG_CFG,
    v_prev_xy: Sequence[float] | None = None,
    v_new_xy: Sequence[float] | None = None,
    tx_power_w: float | None = None,
) -> float:
    """Per-UAV energy drain from ACTUAL accepted speed (or v_prev->v_new with accel) + own TX airtime."""
    if v_prev_xy is not None and v_new_xy is not None:
        p_prop = zeng_propulsion_power_with_accel_w(v_prev_xy, v_new_xy, dt_s, cfg)
    else:
        p_prop = zeng_propulsion_power_w(actual_speed_mps, cfg)
    p_flight = p_prop + cfg.avionics_w
    pa_w = cfg.rf_tx_pa_w if tx_power_w is None else rf_pa_dc_power_w(tx_power_w)
    return p_flight * dt_s + pa_w * max(0.0, float(own_tx_airtime_s))


def rf_pa_dc_power_w(tx_power_w: float, p_circuit_w: float = 0.5, eta_pa: float = 0.20) -> float:
    """Linear PA DC power model: 3.0 W at P_tx=0.50 W (v6.1 baseline), 0.75 W at P_tx=0.05 W."""
    return float(p_circuit_w) + max(0.0, float(tx_power_w)) / max(1e-3, float(eta_pa))
