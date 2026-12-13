"""V287: locally recognize a rectangular building if its footprint intersects FOV.

Transfer of Zhang et al. (2024), Eq. (26) to urban buildings:
  * The FOV/footprint *intersection* is used only to gate which buildings count
    as detected; this predicate is an explicit scenario assumption, NOT a
    claimed formula from the Zhang paper.
  * Once detected, the sensor returns UAV-minus-center XY (normalized), in
    nearest-center-first order, followed by (1,1) placeholders. Exactly 40D.
  * No half-width, half-length, obstacle ID or direct global geometry in actor.
  * A detected partial surface is assumed to identify a full obstacle center.
    No active perception, 3-D line-of-sight or LiDAR reconstruction is modeled.

The physics still uses the true rectangular building footprint for collisions.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.zhang_eq26_nfz_v286 import MAX_NFZ_V286, NFZ_OBS_DIM_V286


if HAS_WARP:
    @wp.kernel
    def _zhang_eq26_footprint_v287(
        positions: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        buildings: wp.array2d(dtype=wp.float32),
        output: wp.array3d(dtype=wp.float32),
        num_buildings: int,
        building_stride: int,
        fov_radius_m: float,
        map_size_m: float,
    ):
        e, u = wp.tid()
        x = positions[e,u,0]
        y = positions[e,u,1]
        radius2 = fov_radius_m * fov_radius_m
        for k in range(MAX_NFZ_V286):
            output[e,u,2*k] = 1.0
            output[e,u,2*k+1] = 1.0
        if battery[e,u]<=0.0:
            return
        # Zhang Eq.(26): detected relative-center positions, then R padding.
        # Deterministic selection is nearest-center-first (ties by scene index).
        last_d2 = float(-1.0)
        last_index = int(-1)
        for k in range(MAX_NFZ_V286):
            best_d2 = float(1.0e20)
            best_index = int(-1)
            best_rel_x = float(0.0)
            best_rel_y = float(0.0)
            for j in range(num_buildings):
                index = e * building_stride + j if building_stride > 0 else j
                bx = buildings[index,0]
                by = buildings[index,1]
                halfx = buildings[index,2]
                halfy = -buildings[index,3]  # rectangle sentinel in V284
                # Distance to closest point of rectangle (NOT to its center).
                nearest_x = wp.clamp(x, bx-halfx, bx+halfx)
                nearest_y = wp.clamp(y, by-halfy, by+halfy)
                edge_dx = x-nearest_x
                edge_dy = y-nearest_y
                if edge_dx*edge_dx + edge_dy*edge_dy <= radius2:
                    rel_x = x-bx
                    rel_y = y-by
                    d2 = rel_x*rel_x + rel_y*rel_y
                    eligible = (d2 > last_d2) or (d2 == last_d2 and j > last_index)
                    if eligible and (d2 < best_d2 or (d2 == best_d2 and j < best_index)):
                        best_d2 = d2
                        best_index = j
                        best_rel_x = rel_x
                        best_rel_y = rel_y
            if best_index >= 0:
                output[e,u,2*k] = best_rel_x/map_size_m
                output[e,u,2*k+1] = best_rel_y/map_size_m
                last_d2 = best_d2
                last_index = best_index
            else:
                break


def eq26_footprint_from_world_v287(world, *, learner_device: str):
    """Local (env,6,40) center-only observation after FOV/footprint recognition."""
    import torch
    if not HAS_WARP:
        raise RuntimeError('V287 obstacle sensing requires NVIDIA Warp')
    p=world.params
    num_buildings=int(p.num_buildings)
    if not bool(p.rectangular_buildings) or not (0 <= num_buildings <= MAX_NFZ_V286):
        raise ValueError('V287 requires at most 20 rectangular buildings')
    if int(world.buffers['positions'].shape[1]) < 6:
        raise ValueError('V287 requires six UAV slots')
    if not 0.0 < float(p.fov_radius_m) <= 250.0:
        raise ValueError('V287 invalid footprint-sensing radius')
    if getattr(world,'_zhang_eq26_footprint_scratch_v287',None) is None:
        world._zhang_eq26_footprint_scratch_v287 = wp.empty(
            (world.envs,6,NFZ_OBS_DIM_V286),dtype=wp.float32,device=world.device)
    cache=world._zhang_eq26_footprint_scratch_v287
    world._launch(_zhang_eq26_footprint_v287, (world.envs,6), [
        world.buffers['positions'],world.buffers['battery'],world.build_wp,cache,
        num_buildings,int(world.b_stride),float(p.fov_radius_m),1000.0,
    ])
    return wp.to_torch(cache).to(device=learner_device,dtype=torch.float32,copy=True)
