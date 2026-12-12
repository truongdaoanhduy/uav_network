"""Bridge the new 7-radio Dec-POMDP environment to retained MATD3/MASAC.

The earlier learner assumed obs[..., 9] is the alive mask and the last
(num_agents+1) observation values represent legal destination actions.
Our experimental sensor map instead returns 514 features plus an external
boolean route mask. We DO NOT silently reinterpret the map's feature #9.
The original distance scalar is preserved as an extra feature.

Original policy motor branch has XY + TX head. This scenario has fixed TX
power, so TX action is intentionally ignored (not silently used as watts).
"""
from __future__ import annotations

import numpy as np

ACTOR_N=6
RAW_DIM=514
RAW_DIM_V2=549
SUPPORTED_RAW_DIMS=(RAW_DIM, RAW_DIM_V2)
DISC_DIM=7
DISC_DIM_COMPACT3=3
ACTOR_POLICY_DIM=RAW_DIM+1+DISC_DIM
ACTOR_POLICY_DIM_V2=RAW_DIM_V2+1+DISC_DIM_COMPACT3
ALIVE_FEATURE_INDEX=9
SOURCE_SOC_INDEX=4


def encode_actor_input(observation, route_mask):
    """Return policy obs shape (...,6,522), without reading ground truth."""
    obs=np.asarray(observation,dtype=np.float32)
    mask=np.asarray(route_mask)
    if obs.shape[-2:] != (ACTOR_N,RAW_DIM):
        raise ValueError("Expected local 7-radio actor observations (..., 6, 514)")
    if mask.shape != obs.shape[:-1]+(DISC_DIM,):
        raise ValueError("Expected separate route mask (..., 6, 7)")
    if not np.isfinite(obs).all():
        raise ValueError("Actor observation must be finite")
    if not np.all(np.isin(mask,[0,1])) or not np.all(mask[...,0]==1):
        raise ValueError("Route mask must be boolean with silent action legal")
    encoded=obs.copy()
    saved_gcs_distance=encoded[...,ALIVE_FEATURE_INDEX:ALIVE_FEATURE_INDEX+1].copy()
    encoded[...,ALIVE_FEATURE_INDEX]=(obs[...,SOURCE_SOC_INDEX]>0).astype(np.float32)
    return np.concatenate((encoded,saved_gcs_distance,mask.astype(np.float32)),axis=-1)


def make_critic_state(encoded_obs):
    """Centralized critic sees joint local policy inputs, not truth/oracle."""
    enc=np.asarray(encoded_obs,dtype=np.float32)
    if enc.shape[-2:] != (ACTOR_N,ACTOR_POLICY_DIM):
        raise ValueError("Expected encoded actors (...,6,522)")
    if not np.isfinite(enc).all():
        raise ValueError("Nonfinite encoded observation")
    return enc.reshape(enc.shape[:-2]+(ACTOR_N*ACTOR_POLICY_DIM,)).copy()


def decode_policy_action(continuous,destination,route_mask,*,v_max_mps):
    """Turn XY network controls into bounded m/s; never use RF head.

    The policy's arbitrary action outside [-1,1] is clipped then normalized
    onto a unit disk (to obey vector speed bound, not just per-axis bounds).
    Illegal network destinations fail closed rather than being silently sent.
    """
    controls=np.asarray(continuous,dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != 3 or not np.isfinite(controls).all():
        raise ValueError("Expected finite continuous controls shape (N, 3)")
    return decode_policy_action_2d(controls[:, :2], destination, route_mask, v_max_mps=v_max_mps)


def decode_tx_power_w(continuous, *, p_min_w: float = 0.05, p_max_w: float = 0.50) -> np.ndarray:
    """Map policy continuous RF head controls[:, 2] in [-1, 1] to per-UAV TX power in Watts."""
    controls = np.asarray(continuous, dtype=np.float64)
    if controls.ndim != 2 or controls.shape[0] < 1 or controls.shape[1] != 3 or not np.isfinite(controls).all():
        raise ValueError("Expected finite continuous controls shape (N, 3)")
    if not (0.0 < p_min_w <= p_max_w):
        raise ValueError("Require 0 < p_min_w <= p_max_w")
    a_rf = np.clip(controls[:, 2], -1.0, 1.0)
    return (p_min_w + 0.5 * (a_rf + 1.0) * (p_max_w - p_min_w)).astype(np.float64)


def step_from_policy_action(env, policy_action, route_mask, *, power_control: str):
    """Run one real packet/flight step from the complete MARL policy action.

    Exactly one of the learned or fixed RF experiments may be selected; do not
    train a dead 3rd actor dimension while silently keeping TX power fixed.
    """
    if power_control not in ("fixed", "learned"):
        raise ValueError("power_control must be 'fixed' or 'learned'")
    learned = power_control == "learned"
    if bool(env.cfg.enable_tx_power_control) != learned:
        raise ValueError("power_control must match enable_tx_power_control in scenario config")
    action_array = np.asarray(policy_action.continuous)
    # C103 fail-closed: fixed TX supports precisely two learned XY controls.
    expected_shape = (env.actor_n, 3 if learned else 2)
    if action_array.shape != expected_shape:
        raise ValueError(f"C103 action ABI: power_control={power_control!r} requires "
                         f"continuous action shape {expected_shape}; got {action_array.shape}. "
                         "Fixed TX power learns exactly two XY controls.")
    if learned:
        velocity, destination = decode_policy_action(
            action_array, policy_action.destination, route_mask,
            v_max_mps=env.cfg.v_max_mps,
        )
    else:
        velocity, destination = decode_policy_action_2d(
            action_array, policy_action.destination, route_mask,
            v_max_mps=env.cfg.v_max_mps,
        )
    powers = (
        decode_tx_power_w(
            policy_action.continuous,
            p_min_w=env.cfg.tx_power_min_w,
            p_max_w=env.cfg.tx_power_max_w,
        )
        if learned else None
    )
    return env.step(velocity, destination, tx_power_w=powers)


def encode_actor_input_scalable(observation, route_mask):
    """N-invariant actor encoder: accepts (..., N, 514|549) + (..., N, D) -> (..., N, raw + 1 + D)."""
    obs = np.asarray(observation, dtype=np.float32)
    mask = np.asarray(route_mask)
    if obs.ndim < 2 or obs.shape[-1] not in SUPPORTED_RAW_DIMS:
        raise ValueError(f"Expected local actor observations last dim in {SUPPORTED_RAW_DIMS}")
    if mask.shape[:-1] != obs.shape[:-1] or mask.shape[-1] < 2:
        raise ValueError("Expected route mask shape (..., N, D) with D >= 2")
    if not np.isfinite(obs).all():
        raise ValueError("Actor observation must be finite")
    if not np.all(np.isin(mask, [0, 1])) or not np.all(mask[..., 0] == 1):
        raise ValueError("Route mask must be binary with silent action legal")
    encoded = obs.copy()
    saved_gcs_distance = encoded[..., ALIVE_FEATURE_INDEX : ALIVE_FEATURE_INDEX + 1].copy()
    encoded[..., ALIVE_FEATURE_INDEX] = (obs[..., SOURCE_SOC_INDEX] > 0).astype(np.float32)
    return np.concatenate((encoded, saved_gcs_distance, mask.astype(np.float32)), axis=-1)


def decode_policy_action_2d(continuous_xy, destination, route_mask, *, v_max_mps: float, disk_mode: int = 0):
    """v6.3 Q1-Clean 2D velocity decoder (continuous_dim=2, NO redundant RF head) for any N UAVs."""
    controls = np.asarray(continuous_xy, dtype=np.float64)
    dest = np.asarray(destination)
    mask = np.asarray(route_mask)
    if controls.ndim != 2 or controls.shape[1] != 2:
        raise ValueError("Expected continuous_xy shape (N, 2) with no redundant RF head")
    n_uav = controls.shape[0]
    if dest.shape != (n_uav,) or mask.ndim != 2 or mask.shape[0] != n_uav:
        raise ValueError("Mismatched N across continuous_xy, destination, and route_mask")
    disc_dim = mask.shape[1]
    if not np.isfinite(controls).all() or not np.isfinite(v_max_mps) or v_max_mps <= 0.0:
        raise ValueError("Controls and maximum speed must be finite positive")
    if not np.issubdtype(dest.dtype, np.integer) or np.any((dest < 0) | (dest >= disc_dim)):
        raise ValueError(f"Destination must be integer in [0, {disc_dim - 1}]")
    if not np.all(np.isin(mask, [0, 1])) or not np.all(mask[:, 0] == 1):
        raise ValueError("Route mask must be binary and include silent")
    if np.any(mask[np.arange(n_uav), dest] == 0):
        raise ValueError("Policy chose an unavailable destination")
    from zhang_xue.gpu.v215_disk_math import square_to_disk
    xy = square_to_disk(controls, disk_mode)
    return (xy * v_max_mps).astype(np.float64), dest.astype(np.int64, copy=True)


def make_critic_state_scalable(encoded_obs):
    """Joint actor-information state; no access to simulator ground truth."""
    enc = np.asarray(encoded_obs, dtype=np.float32)
    if enc.ndim < 2 or enc.shape[-1] < RAW_DIM + 3 or not np.isfinite(enc).all():
        raise ValueError("Expected finite encoded shape (..., N, policy_obs_dim)")
    return enc.reshape(enc.shape[:-2] + (enc.shape[-2] * enc.shape[-1],)).copy()


def encode_actor_input_torch(raw_obs, route_mask):
    """Torch single-source-of-truth ABI encoder: (..., N, 514|549) + (..., N, D) -> (..., N, raw+1+D)."""
    import torch
    if raw_obs.ndim < 2 or int(raw_obs.shape[-1]) not in SUPPORTED_RAW_DIMS:
        raise ValueError(f"Expected raw_obs last dim in {SUPPORTED_RAW_DIMS}, got {tuple(raw_obs.shape)}")
    if route_mask.shape[:-1] != raw_obs.shape[:-1] or int(route_mask.shape[-1]) < 2:
        raise ValueError(f"Expected route_mask shape (..., N, D>=2), got {tuple(route_mask.shape)}")
    encoded = raw_obs.clone()
    dist = encoded[..., ALIVE_FEATURE_INDEX : ALIVE_FEATURE_INDEX + 1].clone()
    encoded[..., ALIVE_FEATURE_INDEX] = (raw_obs[..., SOURCE_SOC_INDEX] > 0).to(torch.float32)
    return torch.cat([encoded, dist, route_mask.to(dtype=torch.float32)], dim=-1)


def scale_normalized_xy_to_mps(norm_xy, *, v_max_mps: float, disk_mode: int = 0) -> np.ndarray:
    """V115 unified C38 ABI: map normalized [-1, 1] XY actions onto unit-disk * v_max_mps (matches Warp)."""
    controls = np.asarray(norm_xy, dtype=np.float64)
    if controls.ndim != 2 or controls.shape[1] != 2:
        raise ValueError("Expected normalized continuous XY controls shape (N, 2)")
    if not np.isfinite(controls).all() or not np.isfinite(v_max_mps) or v_max_mps <= 0.0:
        raise ValueError("Controls and v_max_mps must be finite positive")
    from zhang_xue.gpu.v215_disk_math import square_to_disk
    xy = square_to_disk(controls, disk_mode)
    return (xy * float(v_max_mps)).astype(np.float64)


def step_normalized_xy_2d(env, norm_xy, destination, route_mask):
    """V115 unified C38 CPU step using normalized [-1, 1] XY actions (1-to-1 with Warp GPU ABI)."""
    vel_mps, dest = decode_policy_action_2d(
        norm_xy, destination, route_mask, v_max_mps=float(env.cfg.v_max_mps)
    )
    return env.step(vel_mps, dest)


# V277 observation ablation. The simulated sensor, DS ledger, FoV, PHY/MAC,
# routing and GCS confirmation retain their original, uncompressed state.
# This changes only which *derived features* the neural policy consumes.
def actor_observation_dim_v277(raw_dim: int, mode: str = 'full553', route_mask_dim: int = 3) -> int:
    """Return learner input size; reject unknown sensor or action schemas."""
    if mode not in ('full553', 'ds_lean353', 'zhang_local55', 'zhang_local55_building_fov', 'zhang_eq26_local95', 'zhang_eq26_footprint95', 'zhang_eq26_footprint60', 'zhang_obstacle3_50', 'zhang_obstacle_peer65'):
        raise ValueError(f'Unknown actor observation mode: {mode!r}')
    if mode == 'zhang_obstacle_peer65':
        if raw_dim != 514 or route_mask_dim != 3:
            raise ValueError('V333 peer65 requires raw514 and 3-way route mask')
        return 65
    if mode == 'zhang_obstacle3_50':
        if raw_dim != 514 or route_mask_dim != 3:
            raise ValueError('zhang_obstacle3_50 requires raw514 and three-way route mask')
        return 50
    if mode == 'zhang_eq26_footprint60':
        if raw_dim != 514 or route_mask_dim != 3:
            raise ValueError('zhang_eq26_footprint60 requires raw514 and a compact 3-way route mask')
        return 60
    if mode in ('ds_lean353', 'zhang_local55', 'zhang_local55_building_fov', 'zhang_eq26_local95', 'zhang_eq26_footprint95'):
        if raw_dim != 549 or route_mask_dim != 3:
            raise ValueError(f'{mode} requires 549 raw features and three route-mask flags')
        return (95 if mode in ('zhang_eq26_local95', 'zhang_eq26_footprint95') else 155 if mode == 'zhang_local55_building_fov'
                else 55 if mode == 'zhang_local55' else 353)
    if raw_dim not in SUPPORTED_RAW_DIMS:
        raise ValueError(f'Unsupported raw observation dimension: {raw_dim}')
    if route_mask_dim < 2:
        raise ValueError('Expected at least 2 route-mask actions')
    return raw_dim + 1 + route_mask_dim


def encode_actor_observation_v277(raw_observation, route_mask, mode: str = 'full553', *, local_ds=None, building_fov=None, peer_fov=None, peer_fov_radius_m:float=200.0, strict_host_checks: bool = True):
    """Serialize policy features without introducing simulator truth or GCS oracle.

    full553: all five 10x10 maps.
    ds_lean353: three 10x10 pooled DS maps + telemetry/HELLO/GCS/mask.
    zhang_local55: exactly F/U of the UAV's *native 20x20 cell*, supplied
      independently from its own receiver ledger (never a pooled 10x10 cell);
      retains same telemetry/HELLO/GCS/mask features as V279.
    zhang_local55_building_fov: append 20x5 locally visible rectangular
      building records before the final 3 communication-mask bits (155D).
    zhang_eq26_local95: 20x2 detected NFZ-center relative XY pairs packed
      before the final 3 communication-mask bits (95D, Zhang Eq.26).
    zhang_obstacle_peer65: 50D Zhang obstacle baseline + 5 UAV peers x 3D
      [distance, self_x-peer_x, self_y-peer_y] gated by configured FoV
      (200m historical V333/V334; h-derived in V336),
      pad all three values by one outside FoV (D5-05), no HELLO pose telemetry.
    zhang_obstacle3_50: source HELLO90, 514D raw -> 50D learner;
      10x3 distance to rectangular boundary plus relative center xy, normalized;
      circular 50 m FOV and zero padding (Drones 2024, Sec. 4.2 adaptation).
    zhang_eq26_footprint60: source HELLO90, 514D raw -> 60D learner;
      14 own features + 2 private native-cell DS + 1 GCS distance +
      40 FoV rectangle-center coordinates + 3 route mask values.
    zhang_eq26_footprint95: the same 95D ABI, except detection requires
      intersecting the rectangular footprint, not its center within FOV.
    """
    if mode not in ('full553', 'ds_lean353', 'zhang_local55', 'zhang_local55_building_fov', 'zhang_eq26_local95', 'zhang_eq26_footprint95', 'zhang_eq26_footprint60', 'zhang_obstacle3_50', 'zhang_obstacle_peer65'):
        raise ValueError(f'Unknown actor observation mode: {mode!r}')
    if mode != 'full553':
        required_dim = 514 if mode in ('zhang_eq26_footprint60','zhang_obstacle3_50','zhang_obstacle_peer65') else 549
        if raw_observation.shape[-1] != required_dim or route_mask.shape[-1] != 3:
            raise ValueError(f'{mode} requires raw{required_dim} and a compact 3-way route mask')
    if mode in ('zhang_local55', 'zhang_local55_building_fov', 'zhang_eq26_local95', 'zhang_eq26_footprint95', 'zhang_eq26_footprint60', 'zhang_obstacle3_50', 'zhang_obstacle_peer65'):
        if local_ds is None or local_ds.shape != raw_observation.shape[:-1] + (2,):
            raise ValueError('zhang_local55 requires private native-cell [F,U] for each UAV')
    elif local_ds is not None:
        raise ValueError('Do not pass local_ds to non-local observation modes')
    if mode == 'zhang_local55_building_fov':
        if building_fov is None or building_fov.shape != raw_observation.shape[:-1] + (100,):
            raise ValueError('V285 needs 20x5 locally visible building features')
    elif mode in ('zhang_obstacle3_50','zhang_obstacle_peer65'):
        if building_fov is None or building_fov.shape != raw_observation.shape[:-1] + (30,):
            raise ValueError('V332 requires (env,6,30) Zhang obstacle triples')
    elif mode in ('zhang_eq26_local95','zhang_eq26_footprint95','zhang_eq26_footprint60'):
        if building_fov is None or building_fov.shape != raw_observation.shape[:-1] + (40,):
            raise ValueError('V286/V287 need 20x2 locally detected NFZ-center positions')
    elif building_fov is not None:
        raise ValueError('Building features only belong in Zhang obstacle observation modes')
    if mode == 'zhang_obstacle_peer65':
        if peer_fov is None or peer_fov.shape != raw_observation.shape[:-1] + (15,):
            raise ValueError('V333 peer field needs 5x3 local FoV triples')
        import math
        if (isinstance(peer_fov_radius_m,bool) or not isinstance(peer_fov_radius_m,(int,float))
                or not math.isfinite(peer_fov_radius_m) or not 0.0<peer_fov_radius_m<=1000.0):
            raise ValueError('Peer FoV radius must be finite in (0,1000] m')
        radius_norm=peer_fov_radius_m/1000.0+1e-6
        import torch as _torch
        if isinstance(peer_fov, _torch.Tensor):
            if strict_host_checks:
                triples=peer_fov.reshape(*peer_fov.shape[:-1],5,3)
                sentinel=(triples == 1.).all(dim=-1)
                visible=((triples[...,0]>=0.)&(triples[...,0]<=radius_norm)
                         & (triples[...,1:].abs()<=radius_norm).all(dim=-1))
                ok=(bool(_torch.isfinite(triples).all())
                    and bool((sentinel | visible).all()))
            else:
                ok=True
        else:
            triples=np.asarray(peer_fov,dtype=np.float32).reshape(*peer_fov.shape[:-1],5,3)
            sentinel=np.all(triples == 1.,axis=-1)
            visible=((triples[...,0]>=0.)&(triples[...,0]<=radius_norm)
                     & np.all(np.abs(triples[...,1:])<=radius_norm,axis=-1))
            ok=np.isfinite(triples).all() and np.all(sentinel | visible)
        if not ok:
            raise ValueError('Peer triples must be finite and inside configured altitude-derived FoV')
    elif peer_fov is not None:
        raise ValueError('Peer field only valid in V333 peer65 mode')
    if mode in ('zhang_obstacle3_50','zhang_obstacle_peer65'):
        import torch as _torch
        if isinstance(building_fov, _torch.Tensor):
            if strict_host_checks:
                triples=building_fov.reshape(*building_fov.shape[:-1],10,3)
                okay=(bool(_torch.isfinite(triples).all())
                      and bool(((triples[...,0]>=0.) & (triples[...,0]<=1.)).all())
                      and bool((triples[...,1:].abs()<=1.).all()))
            else:
                okay=True
        else:
            triples=np.asarray(building_fov,dtype=np.float32).reshape(*building_fov.shape[:-1],10,3)
            okay=(np.isfinite(triples).all()
                  and np.all((triples[...,0]>=0.)&(triples[...,0]<=1.))
                  and np.all(np.abs(triples[...,1:])<=1.))
        if not okay:
            raise ValueError('V332 requires finite normalized [distance,dx,dy] triples')
    try:
        import torch
        is_torch = isinstance(raw_observation, torch.Tensor)
    except ImportError:
        is_torch = False
    if is_torch:
        encoded = encode_actor_input_torch(raw_observation, route_mask)
        if mode == 'full553':
            return encoded
        if mode == 'ds_lean353':
            return torch.cat((encoded[..., :314], encoded[..., 514:]), dim=-1)
        if not isinstance(local_ds, torch.Tensor) or local_ds.device != encoded.device:
            raise ValueError('local_ds must be on the same torch device as encoded input')
        if strict_host_checks:
            if not bool(torch.isfinite(local_ds).all()) or not bool(((local_ds >= 0.) & (local_ds <= 1.)).all()):
                raise ValueError('local DS F/U masses must be finite in [0,1]')
            if not bool((local_ds.sum(dim=-1) <= 1.0001).all()):
                raise ValueError('F+U may not exceed one for a native DS cell')
        if mode == 'zhang_local55_building_fov':
            if not isinstance(building_fov, torch.Tensor) or building_fov.device != encoded.device:
                raise ValueError('V285 building sensor must be on actor device')
            if strict_host_checks:
                rec = building_fov.reshape(*building_fov.shape[:-1],20,5)
                unseen = rec[...,4] == 0.0
                sentinel = torch.tensor([1.,1.,0.,0.,0.], device=rec.device, dtype=rec.dtype)
                if (not bool(torch.isfinite(rec).all()) or not bool(((rec[...,4]==0.) | (rec[...,4]==1.)).all())
                        or not bool(((~unseen) | (rec==sentinel).all(dim=-1)).all())):
                    raise ValueError('V285 building FOV must mask every unseen record')
            return torch.cat((encoded[..., :14], local_ds.to(torch.float32), encoded[..., 514:-3],
                              building_fov.to(torch.float32), encoded[..., -3:]), dim=-1)
        if mode == 'zhang_obstacle_peer65':
            if (not isinstance(building_fov,torch.Tensor) or building_fov.device!=encoded.device
                    or not isinstance(peer_fov,torch.Tensor) or peer_fov.device!=encoded.device):
                raise ValueError('V333 peer and building sensors must be on Actor device')
            return torch.cat((encoded[...,:14],local_ds.to(torch.float32),encoded[...,514:-3],
                              building_fov.to(torch.float32),peer_fov.to(torch.float32),
                              encoded[...,-3:]),dim=-1)
        if mode == 'zhang_obstacle3_50':
            if not isinstance(building_fov, torch.Tensor) or building_fov.device != encoded.device:
                raise ValueError('V332 obstacle tensor must be on the Actor device')
            return torch.cat((encoded[..., :14],local_ds.to(torch.float32),
                              encoded[...,514:-3],building_fov.to(torch.float32),
                              encoded[...,-3:]),dim=-1)
        if mode in ('zhang_eq26_local95','zhang_eq26_footprint95','zhang_eq26_footprint60'):
            if not isinstance(building_fov, torch.Tensor) or building_fov.device != encoded.device:
                raise ValueError('V286 NFZ-center sensor must be on the Actor device')
            if strict_host_checks:
                pairs = building_fov.reshape(*building_fov.shape[:-1],20,2)
                padding = (pairs==1.0).all(dim=-1)
                if (not bool(torch.isfinite(pairs).all())
                        or not bool(((pairs>=-1.0)&(pairs<=1.0)).all())
                        or not bool((~(pairs==1.0).any(dim=-1) | padding).all())
                        or not bool((~padding[...,:-1] | padding[...,1:]).all())):
                    raise ValueError('V286 Eq26 requires compact center pairs then (1,1) padding')
            return torch.cat((encoded[...,:14],local_ds.to(torch.float32),encoded[...,514:-3],
                              building_fov.to(torch.float32),encoded[...,-3:]),dim=-1)
        return torch.cat((encoded[..., :14], local_ds.to(torch.float32), encoded[..., 514:]), dim=-1)
    encoded = encode_actor_input_scalable(raw_observation, route_mask)
    if mode == 'full553':
        return encoded
    if mode == 'ds_lean353':
        return np.concatenate((encoded[..., :314], encoded[..., 514:]), axis=-1)
    masses=np.asarray(local_ds, dtype=np.float32)
    if (not np.isfinite(masses).all() or (masses < 0.).any() or (masses > 1.).any()
            or (masses.sum(axis=-1)>1.0001).any()):
        raise ValueError('local DS F/U masses must be a valid native-cell BPA subset')
    if mode == 'zhang_local55_building_fov':
        rec=np.asarray(building_fov, dtype=np.float32).reshape(*building_fov.shape[:-1],20,5)
        unseen=rec[...,4]==0.0
        if (not np.isfinite(rec).all() or not np.isin(rec[...,4],[0.,1.]).all()
                or not np.all((~unseen)|np.all(rec==[1.,1.,0.,0.,0.],axis=-1))):
            raise ValueError('V285 building FOV must mask every unseen record')
        return np.concatenate((encoded[..., :14], masses, encoded[..., 514:-3],
                               rec.reshape(*rec.shape[:-2],100), encoded[..., -3:]), axis=-1)
    if mode == 'zhang_obstacle_peer65':
        return np.concatenate((encoded[...,:14],masses,encoded[...,514:-3],
                               np.asarray(building_fov,dtype=np.float32),
                               np.asarray(peer_fov,dtype=np.float32),encoded[...,-3:]),axis=-1)
    if mode == 'zhang_obstacle3_50':
        return np.concatenate((encoded[...,:14],masses,encoded[...,514:-3],
                               np.asarray(building_fov,dtype=np.float32),encoded[...,-3:]),axis=-1)
    if mode in ('zhang_eq26_local95','zhang_eq26_footprint95','zhang_eq26_footprint60'):
        pairs = np.asarray(building_fov,dtype=np.float32).reshape(*building_fov.shape[:-1],20,2)
        padding = np.all(pairs==1.0,axis=-1)
        if (not np.isfinite(pairs).all() or not np.all((pairs>=-1.0)&(pairs<=1.0))
                or not np.all(~np.any(pairs==1.0,axis=-1)|padding)
                or not np.all(~padding[...,:-1]|padding[...,1:])):
            raise ValueError('V286 Eq26 requires compact center pairs then (1,1) padding')
        return np.concatenate((encoded[...,:14],masses,encoded[...,514:-3],
                               pairs.reshape(*pairs.shape[:-2],40),encoded[...,-3:]),axis=-1)
    return np.concatenate((encoded[..., :14], masses, encoded[..., 514:]), axis=-1)
