"""V286: Zhang et al. (2024), Eq. (26) adapted to urban rectangular buildings.

The published model observes relative positions to *detected NFZ centers*,
followed by fixed maximum padding for all undetected NFZs. Zhang does not
specify the exact intersection test for detecting the NFZ, so this study
explicitly adopts CENTER-in-circular-FOV as its observable predicate. The
existing 20 urban building footprints and physics are UNCHANGED: geometry
and size are only used by the world, never sent to the actor by this sensor.

Per-UAV output: (u_x - z_x, u_y - z_y)/1000 for each observed center,
ordered nearest-first, padded with (1,1) to 20 fixed slots => 40 floats.
No global building IDs, exact widths, lengths, visibility flag, or unknown
coordinates are provided, even when a building's footprint reaches the FOV.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp

MAX_NFZ_V286 = 20
NFZ_FEATURES_V286 = 2
NFZ_OBS_DIM_V286 = MAX_NFZ_V286 * NFZ_FEATURES_V286


if HAS_WARP:
    @wp.kernel
    def _zhang_eq26_nfz_centers_v286(
        positions: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        output: wp.array3d(dtype=wp.float32),
        num_buildings: int,
        building_stride: int,
        radius_m: float,
        map_size_m: float,
    ):
        e, u = wp.tid()
        px = positions[e,u,0]
        py = positions[e,u,1]
        radius2 = radius_m * radius_m
        last_d2 = float(-1.0)
        last_index = int(-1)
        # Initialize every slot first: early exit from selection leaves valid padding.
        for k in range(MAX_NFZ_V286):
            output[e,u,2*k] = 1.0
            output[e,u,2*k+1] = 1.0
        if battery[e,u]<=0.0:
            return
        # Compact observed entries first, then padding, just as in Eq.(26).
        # Nearest-first makes ordering deterministic even as scene IDs change.
        for k in range(MAX_NFZ_V286):
            best_d2 = float(radius2 + 1.0)
            best_index = int(-1)
            best_dx = float(0.0)
            best_dy = float(0.0)
            for j in range(num_buildings):
                idx = e * building_stride + j if building_stride > 0 else j
                dx = px - buildings[idx,0]
                dy = py - buildings[idx,1]
                d2 = dx*dx + dy*dy
                eligible = (d2 > last_d2) or (d2 == last_d2 and j > last_index)
                if eligible and d2 <= radius2 and (d2 < best_d2 or (d2 == best_d2 and j < best_index)):
                    best_d2 = d2
                    best_index = j
                    best_dx = dx
                    best_dy = dy
            if best_index >= 0:
                output[e,u,2*k] = best_dx / map_size_m
                output[e,u,2*k+1] = best_dy / map_size_m
                last_d2 = best_d2
                last_index = best_index
            else:
                break


def eq26_obstacles_from_world_v286(world, *, learner_device: str):
    """Generate one local Eq.(26) 40D observation per UAV in each world."""
    import torch
    if not HAS_WARP:
        raise RuntimeError('NVIDIA Warp is required for V286 NFZ-center observations')
    p = world.params
    n = int(p.num_buildings)
    if not bool(p.rectangular_buildings) or n < 0 or n > MAX_NFZ_V286:
        raise ValueError('V286 urban Zhang mode requires 0..20 rectangular buildings')
    if int(world.buffers['positions'].shape[1]) < 6:
        raise ValueError('V286 has a fixed six-agent scenario')
    if not 0.0 < float(p.fov_radius_m) <= 250.0:
        raise ValueError('V286 FOV radius is invalid or unexpectedly large')
    cache = getattr(world, '_zhang_eq26_nfz_scratch_v286', None)
    if cache is None:
        cache = wp.empty((world.envs,6,NFZ_OBS_DIM_V286), dtype=wp.float32, device=world.device)
        world._zhang_eq26_nfz_scratch_v286 = cache
    world._launch(_zhang_eq26_nfz_centers_v286, (world.envs,6), [
        world.buffers['positions'], world.buffers['battery'], world.build_wp, cache,
        n, int(world.b_stride), float(p.fov_radius_m), 1000.0,
    ])
    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=True)
