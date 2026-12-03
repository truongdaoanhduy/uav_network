"""Per-world deterministic procedural V230 geometry, regenerated on *selective* reset.

Flat storage [world * stride + obstacle] avoids reading any other world's map.
The fixed six UAV initial positions and fixed GCS at (0,0,0) remain unchanged.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _mix_seed_v103

if HAS_WARP:
    @wp.func
    def _v232_unit_counter(e: int, ep: int, drone: int, trial: int, seed_value: int, axis: int) -> float:
        # Stateless, domain-separated 32-bit hash. No rejection-stream merge:
        # each (world, episode, UAV, trial, x-vs-y) is keyed afresh.
        world_episode = wp.uint32(ep + 1) * wp.uint32(8192) + wp.uint32(e)
        salt = wp.uint32(drone * 4096 + trial) * wp.uint32(2654435761)
        key = wp.uint32(seed_value) ^ world_episode ^ salt ^ wp.uint32(0x234f5)
        if axis != 0:
            key = key ^ wp.uint32(0xC6BC2796)
        hashed = wp.uint32(_mix_seed_v103(wp.int32(key)))
        return float(hashed >> wp.uint32(8)) * (1.0 / 16777216.0)

    @wp.kernel
    def reset_random_scene_v230(
        done: wp.array(dtype=wp.uint8), ep_id: wp.array(dtype=wp.int32),
        buildings: wp.array2d(dtype=wp.float32), blackouts: wp.array2d(dtype=wp.int32),
        launch_xy: wp.array3d(dtype=wp.float32), errors: wp.array(dtype=wp.uint8),
        n_buildings: int, n_blackouts: int, seed: int, randomize_sizes: int, blackout_shape_id: int,
        uav_initialization_id: int, launch_radius_m: float, rectangular_buildings: int,
        blackout_radius_min_m: int, blackout_radius_max_m: int,
    ):
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        errors[e] = wp.uint8(0)
        # Legacy V230/V231 RNG remains byte-for-byte on the old branch path.
        # V232 uses unique world/episode index and stateless per-candidate keys;
        # avoids old XOR-seed collisions and rejection-stream convergence.
        if uav_initialization_id == 1:
            # 13-bit world id (E<=8192), remaining 19 bits for episode counter.
            # The hash in _mix_seed_v103 is a uint32 bijection (odd multiply).
            if e >= 8192 or ep_id[e] < 0 or ep_id[e] >= 524287:
                errors[e] = wp.uint8(4)
                return
            unique_world_episode = wp.uint32(ep_id[e] + 1) * wp.uint32(8192) + wp.uint32(e)
            seed_key = wp.int32(wp.uint32(seed) ^ unique_world_episode ^ wp.uint32(0x234f5))
            # Warp RNG handles only buildings/blackouts in V232. Spawn uses
            # stateless counter hashing, not 32-bit rand_init streams.
            rng = wp.rand_init(_mix_seed_v103(seed_key))
        else:
            rng = wp.rand_init(_mix_seed_v103(seed ^ (e * 2654435761) ^ ((ep_id[e] + 1) * 11939) ^ 0x234f5))
        for u in range(6):
            if uav_initialization_id == 0:
                launch_xy[e,u,0] = 90.0 + 120.0 * float(u)
                launch_xy[e,u,1] = 110.0 + 30.0 * float(u % 2)
            else:
                placed = int(0)
                for _trial in range(4096):
                    # Counter-based: each (episode, world, UAV, trial) gets
                    # independent draws. Rejection cannot merge RNG streams.
                    # V233 direct random XY; no polar angle, sqrt, cos, or sin.
                    sx = launch_radius_m * _v232_unit_counter(e, ep_id[e], u, _trial, seed, 0)
                    sy = launch_radius_m * _v232_unit_counter(e, ep_id[e], u, _trial, seed, 1)
                    # Compare stored FP32 XY at FP64 precision: float32
                    # squared distance can round a point just OUTSIDE 200m
                    # back inside at the boundary.
                    r2_exact = wp.float64(sx) * wp.float64(sx) + wp.float64(sy) * wp.float64(sy)
                    radius2_exact = wp.float64(launch_radius_m) * wp.float64(launch_radius_m)
                    if r2_exact > radius2_exact:
                        continue
                    # Physical Safety Shield has a 10-m map wall buffer.
                    if sx < 10.0 or sy < 10.0 or sx > 990.0 or sy > 990.0:
                        continue
                    valid = int(1)
                    for j in range(u):
                        dx = sx - launch_xy[e,j,0]
                        dy = sy - launch_xy[e,j,1]
                        if dx*dx + dy*dy <= 2500.0:
                            valid = 0
                            break
                    if valid != 0:
                        launch_xy[e,u,0] = sx
                        launch_xy[e,u,1] = sy
                        placed = 1
                        break
                if placed == 0:
                    errors[e] = wp.uint8(3)
                    return
        for k in range(n_buildings):
            radius = 45.0
            half_len = 0.0
            if rectangular_buildings != 0:
                radius = float(wp.randi(rng,30,61))   # half-width 30..60 m
                half_len = float(wp.randi(rng,25,56)) # half-length 25..55 m
            elif randomize_sizes != 0:
                radius = float(wp.randi(rng,30,61))
            ok = int(0)
            for _try in range(512):
                ix = wp.randi(rng, 2, 18)
                iy = wp.randi(rng, 2, 18)
                x = (float(ix) + 0.5) * 50.0
                y = (float(iy) + 0.5) * 50.0
                valid = int(1)
                for u in range(6):
                    sx = launch_xy[e,u,0]
                    sy = launch_xy[e,u,1]
                    if rectangular_buildings != 0:
                        dx = wp.max(wp.abs(x-sx)-radius,0.0)
                        dy = wp.max(wp.abs(y-sy)-half_len,0.0)
                        if dx*dx + dy*dy < 70.0*70.0:
                            valid = 0
                            break
                    else:
                        clearance = 115.0
                        if randomize_sizes != 0:
                            clearance = radius + 70.0
                        if (x - sx) * (x - sx) + (y - sy) * (y - sy) < clearance * clearance:
                            valid = 0
                            break
                if valid != 0:
                    for j in range(k):
                        dx = x - buildings[e * n_buildings + j, 0]
                        dy = y - buildings[e * n_buildings + j, 1]
                        if rectangular_buildings != 0:
                            prev_hx=buildings[e*n_buildings+j,2]
                            prev_hy=-buildings[e*n_buildings+j,3]
                            if wp.abs(dx)<radius+prev_hx+35.0 and wp.abs(dy)<half_len+prev_hy+35.0:
                                valid=0
                                break
                        else:
                            spacing = 120.0
                            if randomize_sizes != 0:
                                spacing = wp.max(120.0, radius + buildings[e * n_buildings + j, 2] + 50.0)
                            if dx * dx + dy * dy < spacing * spacing:
                                valid = 0
                                break
                if valid != 0:
                    buildings[e * n_buildings + k, 0] = x
                    buildings[e * n_buildings + k, 1] = y
                    buildings[e * n_buildings + k, 2] = radius
                    if rectangular_buildings != 0:
                        # Negative 4th coordinate tags AABB rather than cylinder.
                        buildings[e * n_buildings + k, 3] = -half_len
                    elif randomize_sizes != 0:
                        buildings[e * n_buildings + k, 3] = 75.0
                    else:
                        buildings[e * n_buildings + k, 3] = float(wp.randi(rng, 70, 81))
                    ok = 1
                    break
            if ok == 0:
                errors[e] = wp.uint8(1)
                return
        for k in range(n_blackouts):
            bo_radius = int(3)
            if blackout_shape_id == 2:
                # V235: stored 3rd column is radius in integer METRES (60..110).
                bo_radius = wp.randi(rng, blackout_radius_min_m, blackout_radius_max_m + 1)
            elif randomize_sizes != 0:
                bo_radius = wp.randi(rng, 2, 5)  # V231/V234: radius in CELLS
            ok = int(0)
            for _try in range(512):
                cx = wp.randi(rng, 3, 17)
                cy = wp.randi(rng, 3, 17)
                valid = int(1)
                for j in range(k):
                    if (cx == blackouts[e * n_blackouts + j, 0]
                            and cy == blackouts[e * n_blackouts + j, 1]):
                        valid = 0
                        break
                if valid != 0:
                    for u in range(6):
                        sx_m = launch_xy[e,u,0]
                        sy_m = launch_xy[e,u,1]
                        scx = int(sx_m / 50.0)
                        scy = int(sy_m / 50.0)
                        if blackout_shape_id == 1 or blackout_shape_id == 2:
                            # V235 circle_m radius already in metres; legacy circle is in cells.
                            dx_m = sx_m - (float(cx) + 0.5) * 50.0
                            dy_m = sy_m - (float(cy) + 0.5) * 50.0
                            radius_m = float(bo_radius) if blackout_shape_id == 2 else float(bo_radius) * 50.0
                            if dx_m * dx_m + dy_m * dy_m <= radius_m * radius_m:
                                valid = 0
                                break
                        elif wp.abs(scx - cx) + wp.abs(scy - cy) <= bo_radius:
                            valid = 0
                            break
                if valid != 0:
                    blackouts[e * n_blackouts + k, 0] = cx
                    blackouts[e * n_blackouts + k, 1] = cy
                    blackouts[e * n_blackouts + k, 2] = bo_radius
                    ok = 1
                    break
            if ok == 0:
                errors[e] = wp.uint8(2)
                return
