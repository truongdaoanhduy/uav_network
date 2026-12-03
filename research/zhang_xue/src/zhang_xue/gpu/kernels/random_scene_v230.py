"""Per-world deterministic procedural V230 geometry, regenerated on *selective* reset.

Flat storage [world * stride + obstacle] avoids reading any other world's map.
The fixed six UAV initial positions and fixed GCS at (0,0,0) remain unchanged.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _mix_seed_v103

if HAS_WARP:
    @wp.kernel
    def reset_random_scene_v230(
        done: wp.array(dtype=wp.uint8), ep_id: wp.array(dtype=wp.int32),
        buildings: wp.array2d(dtype=wp.float32), blackouts: wp.array2d(dtype=wp.int32),
        errors: wp.array(dtype=wp.uint8),
        n_buildings: int, n_blackouts: int, seed: int, randomize_sizes: int, blackout_shape_id: int,
    ):
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        errors[e] = wp.uint8(0)
        rng = wp.rand_init(_mix_seed_v103(seed ^ (e * 2654435761) ^ ((ep_id[e] + 1) * 11939) ^ 0x234f5))
        for k in range(n_buildings):
            radius = 45.0
            if randomize_sizes != 0:
                radius = float(wp.randi(rng, 30, 61))
            ok = int(0)
            for _try in range(512):
                ix = wp.randi(rng, 2, 18)
                iy = wp.randi(rng, 2, 18)
                x = (float(ix) + 0.5) * 50.0
                y = (float(iy) + 0.5) * 50.0
                valid = int(1)
                for u in range(6):
                    sx = 90.0 + 120.0 * float(u)
                    sy = 110.0 + 30.0 * float(u % 2)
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
                    if randomize_sizes != 0:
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
            if randomize_sizes != 0:
                bo_radius = wp.randi(rng, 2, 5)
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
                        scx = int((90.0 + 120.0 * float(u)) / 50.0)
                        scy = int((110.0 + 30.0 * float(u % 2)) / 50.0)
                        if blackout_shape_id == 1:
                            sx_m = 90.0 + 120.0 * float(u)
                            sy_m = 110.0 + 30.0 * float(u % 2)
                            dx_m = sx_m - (float(cx) + 0.5) * 50.0
                            dy_m = sy_m - (float(cy) + 0.5) * 50.0
                            radius_m = float(bo_radius) * 50.0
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
