"""v6.7/v7.1 Executable Parameterized Compressed Warp Radio Runtime."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from ..communication.common import CsmaProtocolConfig, APP_HEADER_B, US_PER_BYTE
from .host_masks import checked_reset_mask
from .layout_v67 import (
    ENV_SCALAR_FIELDS_V67,
    LAYOUT_ID_V251,
    K_V67,
    Q_V67,
    Q_V67_MAX,
    assert_network_allocation_fits,
    backing_bytes_per_environment_v67,
    make_shapes_v67,
    v67_gpu_memory_budget,
)
from .state_v67 import (
    FAULT_GENERATION,
    HAS_WARP,
    UAVNETSIM_CCA_W,
    UAVNETSIM_NOISE_W,
    UAVNETSIM_SNR_TH_LIN,
    UAVNETSIM_TX_POWER_W,
    UPSTREAM_DATA_HEADER_US,
    SOURCE_PHY_ACK_CAP,
    wp,
)


def resolve_compact3_actions_v67_np(
    actions: np.ndarray,
    positions_xy: np.ndarray,
    alive_mask: np.ndarray,
    enable_peer_dissemination: bool = True,
    dirty_dest: np.ndarray | None = None,
    can_tx: np.ndarray | None = None,
) -> np.ndarray:
    """Legacy global-position resolver, separate from Warp's default HELLO-local policy."""
    act = np.asarray(actions, dtype=np.int32)
    pos = np.asarray(positions_xy, dtype=np.float32)
    alive = np.asarray(alive_mask, dtype=bool)
    e_n, u_n = act.shape
    gcs_id = u_n
    tx_ok = alive if can_tx is None else (alive & np.asarray(can_tx, dtype=bool))
    dirty = None if dirty_dest is None else np.asarray(dirty_dest, dtype=bool)
    out = np.full((e_n, u_n), -1, dtype=np.int32)
    gcs_mask = (act == 1) & tx_ok
    if dirty is not None:
        gcs_mask = gcs_mask & dirty[:, :, gcs_id]
    out[gcs_mask] = gcs_id
    if not enable_peer_dissemination:
        return out
    peer_mask = (act == 2) & tx_ok
    if not np.any(peer_mask):
        return out
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    eye = np.eye(u_n, dtype=bool)[None, :, :]
    invalid = eye | (~alive[:, None, :])
    if dirty is not None:
        invalid = invalid | (~dirty[:, :, :u_n])
    dist = np.where(invalid, np.inf, dist)
    nearest = np.argmin(dist, axis=-1)
    min_d = np.take_along_axis(dist, nearest[..., None], axis=-1)[..., 0]
    valid_peer = peer_mask & np.isfinite(min_d)
    out[valid_peer] = nearest[valid_peer]
    return out


def normalize_sensing_inputs(cell_id, detected, t_s, *, envs: int, uavs: int, cells: int):
    """Validate signed cell sentinel -1, binary/bool outcome and int16 generation."""
    c = np.asarray(cell_id)
    d = np.asarray(detected)
    if c.shape != (envs, uavs) or d.shape != (envs, uavs):
        raise ValueError("sense_batch requires (envs,uavs) cell and detection arrays")
    if c.dtype.kind not in "iu" or d.dtype.kind not in "iub":
        raise ValueError("cell must be integer and detection must be integer or bool")
    d_int = d.astype(np.int32)
    if np.any((c < -1) | (c >= cells)) or np.any((d_int < 0) | (d_int > 1)):
        raise ValueError("cell_id out of bounds or nonbinary detected flag")
    if isinstance(t_s, bool) or not isinstance(t_s, (int, np.integer)):
        raise ValueError("t_s must be an integer in int16-generation range [0,32767]")
    t_val = int(t_s)
    if not (0 <= t_val <= 32767):
        raise ValueError("t_s must fit int16-generation timestamp range [0,32767]")
    return c.astype(np.int32), d_int, t_val


def normalize_compact_actions(actions, pos_xy, *, envs: int, uavs: int):
    """Validate compact_3 policy-to-network interface without silent casts."""
    a, p = np.asarray(actions), np.asarray(pos_xy, dtype=np.float32)
    if a.shape != (envs, uavs) or a.dtype.kind not in "iu" or np.any((a < 0) | (a > 2)):
        raise ValueError("compact_3 actions must be integer (envs,uavs) in {0,1,2}")
    if p.shape != (envs, uavs, 2) or not np.isfinite(p).all():
        raise ValueError("pos_xy must be finite (envs,uavs,2)")
    return a.astype(np.int32), p


def pending_slot_available(valid: int, now_us: int, expiry_us: int) -> bool:
    """A pending E2E ACK owns its destination slot until expiry or clear."""
    return not bool(valid) or int(now_us) >= int(expiry_us)


def normalize_phy_inputs(positions, buildings, blackout_centers, *, envs: int, radios: int):
    """Fail closed on invalid shapes/NaN *before* allocating or launching GPU kernels."""
    p = np.asarray(positions, dtype=np.float32)
    if p.shape != (envs, radios, 3) or not np.isfinite(p).all():
        raise ValueError(f"positions must be finite ({envs}, {radios}, 3)")
    def geometry_matrix(values, widths, dtype, error):
        try:
            array = np.asarray(values, dtype=dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(error) from exc
        if array.shape == (0,):
            # Accept the legacy empty sequence, but never flatten malformed arrays.
            return array.reshape((0, widths[0]))
        if array.ndim != 2 or array.shape[1] not in widths:
            raise ValueError(error)
        return array

    b = geometry_matrix(buildings, (4, 5), np.float32, "buildings require shape (N,4) or tagged rectangles (N,5)")
    # This adapter has one global blackout_r, not a radius per circle.
    bo = geometry_matrix(
        blackout_centers, (2,), np.float64,
        "blackout centers require shape (M,2); (M,3) per-circle radii are unsupported by this PHY runtime",
    )
    if not np.isfinite(b).all() or not np.isfinite(bo).all():
        raise ValueError("buildings and blackout centers must be finite")
    # Legacy cylinder: (cx,cy,radius,height>0); V234 rectangle:
    # (cx,cy,half_width,-half_length). A negative final component is a
    # tagged rectangle, NOT an invalid negative height.
    if (b.shape[0] > 0 and (np.any(b[:, 2] <= 0.0) or np.any(b[:, 3] == 0.0))) or (bo.shape[0] > 0 and not np.all(bo == np.floor(bo))):
        raise ValueError("building radius/halfwidth must be positive and height/negative-halfheight nonzero; blackout centers integers")
    if b.shape[1] == 5 and (np.any(b[:, 3] >= 0.0) or np.any(b[:, 4] <= 0.0)):
        raise ValueError("five-column buildings require tagged rectangles with positive roof heights")
    return p, b, bo.astype(np.int32)


