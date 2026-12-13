"""Per-world deterministic procedural V230 geometry, regenerated on *selective* reset.

Flat storage [world * stride + obstacle] avoids reading any other world's map.
The fixed six UAV initial positions and fixed GCS at (0,0,0) remain unchanged.
"""
from __future__ import annotations
from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _mix_seed_v103

if HAS_WARP:
    @wp.func
    def _low_square_f32_v409(v:float,rounded_square:float)->float:
        # Dekker 12+12-bit split of FP32 mantissa, no fp64 or wp.fma builtin.
        tmp=4097.0*v
        hi=tmp-(tmp-v)
        lo=v-hi
        return (hi*hi-rounded_square)+(2.0*hi*lo)+(lo*lo)

    @wp.func
    def _sqsum_le_fp32_v409(x:float,y:float,limit2:float)->int:
        # Exact product rounding residual from IEEE-754 fused multiply-add.
        x2=x*x
        y2=y*y
        xlo=_low_square_f32_v409(x,x2)
        ylo=_low_square_f32_v409(y,y2)
        hi=x2+y2
        # Knuth TwoSum, compensate both squared products before comparison.
        bv=hi-x2
        lo=(x2-(hi-bv))+(y2-bv)+xlo+ylo
        return 1 if lo<=limit2-hi else 0

    @wp.func
    def _sqsum_le_radius_fp32_v413(x:float,y:float,radius:float)->int:
        # Knuth TwoSum and Dekker product residual for both sides of bound.
        x2=x*x
        y2=y*y
        r2=radius*radius
        hi=x2+y2
        bv=hi-x2
        lo=(x2-(hi-bv))+(y2-bv)+_low_square_f32_v409(x,x2)+_low_square_f32_v409(y,y2)
        rlo=_low_square_f32_v409(radius,r2)
        return 1 if lo-rlo<=r2-hi else 0

    @wp.func
    def _sep_sq_le_fp32_v409(x:float,y:float,px:float,py:float,limit2:float)->int:
        # TwoDiff recovers the rounding error in FP32 coordinate subtraction.
        dx=x-px
        dy=y-py
        bx=x-dx
        by=y-dy
        ex=(x-(dx+bx))+(bx-px)
        ey=(y-(dy+by))+(by-py)
        a2=dx*dx
        b2=dy*dy
        alo=_low_square_f32_v409(dx,a2)
        blo=_low_square_f32_v409(dy,b2)
        hi=a2+b2
        bv=hi-a2
        lo=(a2-(hi-bv))+(b2-bv)+alo+blo
        # Exact squared length of (dx+ex,dy+ey), residuals are tiny.
        lo+=2.0*dx*ex+2.0*dy*ey+ex*ex+ey*ey
        return 1 if lo<=limit2-hi else 0

    @wp.func
    def _v232_unit_counter(e: int, ep: int, drone: int, trial: int, seed_value: int, axis: int) -> float:
        # Stateless, domain-separated 32-bit hash. No rejection-stream merge:
        # each (world, episode, UAV, trial, x-vs-y) is keyed afresh.
        world_episode = wp.uint32(ep + 1) * wp.uint32(8192) + wp.uint32(e)
        salt = wp.uint32(drone * 4096 + trial) * wp.uint32(-1640531535)
        key = wp.uint32(seed_value) ^ world_episode ^ salt ^ wp.uint32(0x234f5)
        if axis != 0:
            key = key ^ wp.uint32(-960747626)
        hashed = wp.uint32(_mix_seed_v103(wp.int32(key)))
        return float(hashed >> wp.uint32(8)) * (1.0 / 16777216.0)

    @wp.func
    def _v240_unit_counter(e: int, ep: int, drone: int, restart: int, trial: int, seed_value: int, axis: int) -> float:
        """Deterministic keyed 64-bit counter; avoids V232 seed XOR world aliasing.

        The 63-bit (seed, world-episode) identifier is injective for legal
        (seed < 2^31, world < 8192, ep < 524287) values. Extra drone,
        restart, trial and axis are separately domain-salted then avalanche
        mixed using SplitMix64 finalizer. No stream merging on rejection.
        """
        world_episode=wp.uint32(ep+1)*wp.uint32(8192)+wp.uint32(e)
        root=(wp.uint64(wp.uint32(seed_value))<<wp.uint64(32)) | wp.uint64(world_episode)
        domain=wp.uint64(((restart*6+drone)*4096+trial)*2+axis)
        z=root ^ (domain * wp.uint64(0x9E3779B97F4A7C15))
        z=(z ^ (z>>wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
        z=(z ^ (z>>wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
        z=z ^ (z>>wp.uint64(31))
        return float((z>>wp.uint64(40)) & wp.uint64(16777215)) * (1.0/16777216.0)

    @wp.func
    def _v242_geometry_seed(e: int, ep: int, seed_value: int) -> int:
        """Mix the full 64-bit (seed, world, episode) key before rand_init.

        V241 seed XOR (world*8192+episode) was not injective across
        DIFFERENT seeds, even though the V240 UAV launch counter was sound.
        The resulting 32-bit RNG state can still collide by pigeonhole,
        but there is no algebraic XOR alias between seed=0,e=1 and seed=1,e=0.
        """
        world_episode=wp.uint32(ep+1)*wp.uint32(8192)+wp.uint32(e)
        z=(wp.uint64(wp.uint32(seed_value))<<wp.uint64(32)) | wp.uint64(world_episode)
        z=(z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
        z=(z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
        z=z ^ (z >> wp.uint64(31))
        return wp.int32(wp.uint32(z & wp.uint64(0xFFFFFFFF)))

    @wp.kernel
    def reset_random_scene_v230(
        done: wp.array(dtype=wp.uint8), ep_id: wp.array(dtype=wp.int32),
        buildings: wp.array2d(dtype=wp.float32), blackouts: wp.array2d(dtype=wp.int32),
        launch_xy: wp.array3d(dtype=wp.float32), errors: wp.array(dtype=wp.uint8),
        n_buildings: int, n_blackouts: int, seed: int, randomize_sizes: int, blackout_shape_id: int,
        uav_initialization_id: int, launch_radius_m: float, rectangular_buildings: int,
        blackout_radius_min_m: int, blackout_radius_max_m: int, scene_v240: int,
    ):
        e = wp.tid()
        if done[e] == wp.uint8(0):
            return
        errors[e] = wp.uint8(0)
        # Legacy V230/V231 RNG remains byte-for-byte on the old branch path.
        # V232 uses unique world/episode index and stateless per-candidate keys;
        # avoids old XOR-seed collisions and rejection-stream convergence.
        if (uav_initialization_id == 1 or scene_v240 != 0) and (e >= 8192 or ep_id[e] < 0 or ep_id[e] >= 524287):
            errors[e] = wp.uint8(4)
            return
        if uav_initialization_id == 1:
            # 13-bit world id (E<=8192), remaining 19 bits for episode counter.
            # The hash in _mix_seed_v103 is a uint32 bijection (odd multiply).
            unique_world_episode = wp.uint32(ep_id[e] + 1) * wp.uint32(8192) + wp.uint32(e)
            seed_key = wp.int32(wp.uint32(seed) ^ unique_world_episode ^ wp.uint32(0x234f5))
            # Warp RNG handles only buildings/blackouts in V232. Spawn uses
            # stateless counter hashing, not 32-bit rand_init streams.
            rng = wp.rand_init(_v242_geometry_seed(e, int(ep_id[e]), seed) if scene_v240 != 0 else _mix_seed_v103(seed_key))
        else:
            rng = wp.rand_init(_v242_geometry_seed(e, int(ep_id[e]), seed) if scene_v240 != 0 else
                _mix_seed_v103(seed ^ (wp.int32(wp.uint32(e)*wp.uint32(-1640531535))) ^ ((ep_id[e] + 1) * 11939) ^ 0x234f5))
        if scene_v240 != 0 and uav_initialization_id == 1:
            launch_success=int(0)
            for _restart in range(100):
                team_ok=int(1)
                for u in range(6):
                    placed=int(0)
                    for _trial in range(4096):
                        sx=launch_radius_m*_v240_unit_counter(e,ep_id[e],u,_restart,_trial,seed,0)
                        sy=launch_radius_m*_v240_unit_counter(e,ep_id[e],u,_restart,_trial,seed,1)
                        if _sqsum_le_radius_fp32_v413(sx,sy,launch_radius_m)==0:
                            continue
                        if sx<10.0 or sy<10.0 or sx>990.0 or sy>990.0:
                            continue
                        valid=int(1)
                        for j in range(u):
                            if _sep_sq_le_fp32_v409(
                                    sx,sy,launch_xy[e,j,0],launch_xy[e,j,1],2500.0)!=0:
                                valid=0
                                break
                        if valid != 0:
                            launch_xy[e,u,0]=sx
                            launch_xy[e,u,1]=sy
                            placed=1
                            break
                    if placed==0:
                        team_ok=0
                        break
                if team_ok!=0:
                    launch_success=1
                    break
            if launch_success==0:
                errors[e]=wp.uint8(3)
                return
        else:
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
                        # D5-06: compensated FP32 Dekker distance rejects
                        # outside-radius samples without FP64 device ops.
                        if _sqsum_le_radius_fp32_v413(sx,sy,launch_radius_m)==0:
                            continue
                        # Physical Safety Shield has a 10-m map wall buffer.
                        if sx < 10.0 or sy < 10.0 or sx > 990.0 or sy > 990.0:
                            continue
                        valid = int(1)
                        for j in range(u):
                            if _sep_sq_le_fp32_v409(
                                    sx,sy,launch_xy[e,j,0],launch_xy[e,j,1],2500.0)!=0:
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
        building_layout_success=int(0)
        # Preserve the first candidate stream for existing seeds. Retry only
        # when a greedy placement reaches a dead-end (scene_v240 only).
        for _building_restart in range(100 if scene_v240 != 0 else 1):
            buildings_ok=int(1)
            for k in range(n_buildings):
                radius = 45.0
                half_len = 0.0
                if rectangular_buildings != 0:
                    if scene_v240 != 0:
                        radius = 0.5 * float(wp.randi(rng,70,121))  # full width 70..120m
                        half_len = 0.5 * float(wp.randi(rng,80,141)) # full length 80..140m
                    else:
                        radius = float(wp.randi(rng,30,61))
                        half_len = float(wp.randi(rng,25,56))
                elif randomize_sizes != 0:
                    radius = float(wp.randi(rng,30,61))
                if rectangular_buildings == 0:
                    half_len=radius  # circles must use radius on BOTH axes
                ok = int(0)
                for _try in range(512):
                    ix = wp.randi(rng, 2, 18)
                    iy = wp.randi(rng, 2, 18)
                    x = (float(ix) + 0.5) * 50.0
                    y = (float(iy) + 0.5) * 50.0
                    if scene_v240 != 0:
                        x = wp.randf(rng, radius + 10.0, 990.0 - radius)
                        y = wp.randf(rng, half_len + 10.0, 990.0 - half_len)
                    valid = int(1)
                    if scene_v240 != 0:
                        # Keep obstacle footprint >=160m from GCS launch region.
                        if rectangular_buildings != 0:
                            d0x=wp.max(x-radius,0.0)
                            d0y=wp.max(y-half_len,0.0)
                            if d0x*d0x+d0y*d0y < 160.0*160.0:
                                valid=0
                        else:
                            required=160.0+radius
                            if x*x+y*y < required*required:
                                valid=0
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
                                margin=20.0 if scene_v240 != 0 else 35.0
                                if wp.abs(dx)<radius+prev_hx+margin and wp.abs(dy)<half_len+prev_hy+margin:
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
                    buildings_ok = int(0)
                    break
            if buildings_ok!=0:
                building_layout_success=1
                break
        if building_layout_success==0:
            errors[e]=wp.uint8(1)
            return
        blackout_layout_success=int(0)
        for _blackout_restart in range(100 if scene_v240 != 0 else 1):
            blackouts_ok=int(1)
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
                        ox = blackouts[e*n_blackouts+j,0]
                        oy = blackouts[e*n_blackouts+j,1]
                        if cx==ox and cy==oy:
                            valid=0
                            break
                        if scene_v240 != 0:
                            oradius = blackouts[e*n_blackouts+j,2]
                            dx = float(cx-ox)*50.0
                            dy = float(cy-oy)*50.0
                            scale=1.0 if blackout_shape_id == 2 else 50.0
                            safe_r=float(bo_radius+oradius)*scale
                            if dx*dx + dy*dy < safe_r*safe_r:
                                valid=0
                                break
                    if scene_v240 != 0:
                        mx = (float(cx)+0.5)*50.0
                        my = (float(cy)+0.5)*50.0
                        required = float(bo_radius)*(1.0 if blackout_shape_id == 2 else 50.0)+155.0
                        if mx*mx+my*my < required*required:
                            valid=0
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
                    blackouts_ok=0
                    break
            if blackouts_ok != 0:
                blackout_layout_success=1
                break
        if blackout_layout_success==0:
            errors[e]=wp.uint8(2)
            return
