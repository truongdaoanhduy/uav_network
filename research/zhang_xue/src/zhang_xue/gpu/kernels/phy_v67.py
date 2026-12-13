"""v6.7/v7.1 Parameterized 3D Urban NLoS + Blackout PHY Kernels (race-free row ownership)."""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from zhang_xue.gpu.state_v67 import HAS_WARP, wp
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE as _US
from zhang_xue.gpu.kernels.rect_geometry_v234 import _rectangle_height_v251, _segment_hits_rect3d_height_v251
from zhang_xue.gpu.kernels.roof_diffraction_v250 import roof_loss_rect_db
if HAS_WARP:
    from zhang_xue.gpu.kernels.roof_diffraction_v250 import _roof_loss_rect_v250


# Exact chosen UavNetSim A2A model sourced from phy/a2a.py at the pin.
# Two- and three-power fast paths are valid ONLY for the pinned models.
A2A_LOS_EXP: float = _US["a2a_los_exponent"]
A2A_NLOS_EXP: float = _US["a2a_nlos_exponent"]
assert (A2A_LOS_EXP, A2A_NLOS_EXP) == (2.0, 3.0), "Warp A2A fast path needs revision for new source model"
G0_1M: float = _US["a2a_reference_gain_1m"]
EXCESS_NLOS_LIN: float = _US["a2a_nlos_loss_linear"]


def compute_channel_gain_v67_np(
    pos: np.ndarray,
    buildings: Sequence[tuple[float, ...]],
    blackout_centers: Sequence[Tuple[int, int]],
    blackout_r: int,
    grid_w: int,
    cell_size_m: float,
    alive: np.ndarray | None = None,
    *,
    obstacle_model: str = "binary_nlos",
    per_building_loss_db: float = 12.0,
    blackout_shape: str = "manhattan",
) -> np.ndarray:
    """Parameterized NumPy reference matching `compute_channel_gain_v67` bit-for-bit."""
    if obstacle_model not in ("binary_nlos", "multi_obstacle", "rf_opaque", "rooftop_knife_edge", "uavnetsim_a2a"):
        raise ValueError(f"Invalid obstacle_model: {obstacle_model}")
    if not math.isfinite(per_building_loss_db) or per_building_loss_db < 0:
        raise ValueError("per_building_loss_db must be finite and non-negative")
    if blackout_shape not in ("manhattan", "circle", "circle_m"):
        raise ValueError("unknown blackout_shape")
    p = np.asarray(pos, dtype=np.float32)
    e_n, r_n, _ = p.shape
    gain = np.zeros((e_n, r_n, r_n), dtype=np.float32)
    b_arr = np.asarray(buildings, dtype=np.float32)
    if obstacle_model=='rooftop_knife_edge' and len(b_arr)>0 and np.any(b_arr[:,3]>=0.0):
        raise ValueError('rooftop model requires rectangular buildings')
    bo_arr = np.asarray(blackout_centers, dtype=np.int32)

    def _in_bo(x: float, y: float) -> bool:
        # Mirror Warp _in_blackout_v67: the Manhattan mask is limited to
        # grid cells; coordinates outside the world are not grid cell (0,0).
        if blackout_shape == 'manhattan' and (x<0.0 or y<0.0 or x>grid_w*cell_size_m or y>grid_w*cell_size_m):
            return False
        cx = max(0, min(grid_w - 1, int(math.floor(x / cell_size_m))))
        cy = max(0, min(grid_w - 1, int(math.floor(y / cell_size_m))))
        for m in range(len(bo_arr)):
            radius = int(bo_arr[m, 2]) if bo_arr.ndim == 2 and bo_arr.shape[1] >= 3 else int(blackout_r)
            if blackout_shape in ("circle", "circle_m"):
                dx_m = x - (int(bo_arr[m, 0]) + 0.5) * cell_size_m
                dy_m = y - (int(bo_arr[m, 1]) + 0.5) * cell_size_m
                r_m = radius if blackout_shape == "circle_m" else radius * cell_size_m
                if dx_m * dx_m + dy_m * dy_m <= r_m**2:
                    return True
            elif abs(cx - int(bo_arr[m, 0])) + abs(cy - int(bo_arr[m, 1])) <= radius:
                return True
        return False

    for e in range(e_n):
        for i in range(r_n):
            if alive is not None and not bool(alive[e, i]):
                continue
            if _in_bo(float(p[e, i, 0]), float(p[e, i, 1])):
                continue
            for j in range(i + 1, r_n):
                if alive is not None and not bool(alive[e, j]):
                    continue
                if _in_bo(float(p[e, j, 0]), float(p[e, j, 1])):
                    continue
                xi,yi,zi=(float(v) for v in p[e,i,:3]);xj,yj,zj=(float(v) for v in p[e,j,:3])
                if (xi,yi,zi)>(xj,yj,zj):
                    ax,ay,az,bx1,by1,bz1=xj,yj,zj,xi,yi,zi
                else:
                    ax,ay,az,bx1,by1,bz1=xi,yi,zi,xj,yj,zj
                dx,dy,dz=bx1-ax,by1-ay,bz1-az
                dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
                if obstacle_model == "rooftop_knife_edge":
                    loss = max((roof_loss_rect_db((ax,ay,az),(bx1,by1,bz1), b) for b in b_arr), default=0.0)
                    gain[e,i,j] = gain[e,j,i] = np.float32(G0_1M/(dist*dist)*10.0**(-loss/10.0))
                    continue
                n_blocks = 0
                from zhang_xue.environment.rect_geometry_v234 import segment_box_hit
                for b in range(len(b_arr)):
                    bx, by, br, bh = (float(v) for v in b_arr[b, :4])
                    if bh < 0.0:
                        hit=segment_box_hit((ax,ay,az),(bx1,by1,bz1),b_arr[b])
                    else:
                        # Preserve exact legacy cylinder ray test.
                        fx = ax-bx
                        fy = ay-by
                        a = dx*dx+dy*dy
                        hit=False
                        if a<1e-9:
                            hit=(fx*fx+fy*fy<=br*br and min(az,bz1)<=bh
                                 and max(az,bz1)>=0.0)
                        else:
                            bb=2.0*(fx*dx+fy*dy)
                            cc=fx*fx+fy*fy-br*br
                            disc=bb*bb-4.0*a*cc
                            if disc>=0.0:
                                sd=math.sqrt(disc)
                                t_lo=max(0.0,min((-bb-sd)/(2.0*a),(-bb+sd)/(2.0*a)))
                                t_hi=min(1.0,max((-bb-sd)/(2.0*a),(-bb+sd)/(2.0*a)))
                                if t_lo<=t_hi:
                                    z_lo=az+t_lo*dz
                                    z_hi=az+t_hi*dz
                                    hit=min(z_lo,z_hi)<=bh and max(z_lo,z_hi)>=0.0
                    if hit:
                        n_blocks+=1
                        if obstacle_model!="multi_obstacle":
                            break
                if obstacle_model == "rf_opaque":
                    g = 0.0 if n_blocks else G0_1M / (dist * dist)
                elif obstacle_model == "multi_obstacle":
                    g = G0_1M / (dist * dist) * 10.0 ** (-n_blocks * per_building_loss_db / 10.0)
                else:
                    g = (G0_1M / (dist ** 3.0) * EXCESS_NLOS_LIN) if n_blocks else (G0_1M / (dist * dist))
                gain[e, i, j] = np.float32(g)
                gain[e, j, i] = np.float32(g)
    return gain


if HAS_WARP:
    @wp.func
    def _in_blackout_v67(
        x: float, y: float, grid_w: int, cell_size_m: float,
        blackout_xy: wp.array2d(dtype=wp.int32), n_bo: int, blackout_r: int, bo_off: int, bo_stride: int, blackout_shape_id: int,
    ) -> int:
        if blackout_shape_id == 0 and (x<0.0 or y<0.0 or x>float(grid_w)*cell_size_m or y>float(grid_w)*cell_size_m):
            return 0
        cx = wp.clamp(int(wp.floor(x / cell_size_m)), 0, grid_w - 1)
        cy = wp.clamp(int(wp.floor(y / cell_size_m)), 0, grid_w - 1)
        for m in range(n_bo):
            radius=blackout_xy[bo_off+m,2] if blackout_xy.shape[1]>=3 else blackout_r
            if blackout_shape_id == 1 or blackout_shape_id == 2:
                cx_m = (float(blackout_xy[bo_off + m, 0]) + 0.5) * cell_size_m
                cy_m = (float(blackout_xy[bo_off + m, 1]) + 0.5) * cell_size_m
                dx_m = x - cx_m
                dy_m = y - cy_m
                r_m = float(radius) if blackout_shape_id == 2 else float(radius) * cell_size_m
                if dx_m * dx_m + dy_m * dy_m <= r_m * r_m:
                    return 1
            elif wp.abs(cx - blackout_xy[bo_off + m, 0]) + wp.abs(cy - blackout_xy[bo_off + m, 1]) <= radius:
                return 1
        return 0

    @wp.func
    def _compute_channel_gain_v67_lane(
        e: int, i: int,
        pos: wp.array3d(dtype=wp.float32),
        alive: wp.array2d(dtype=wp.uint8),
        buildings: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32),
        gain: wp.array3d(dtype=wp.float32),
        n_radio: int,
        n_bld: int,
        n_bo: int,
        blackout_r: int,
        grid_w: int,
        cell_size_m: float,
        obstacle_model_id: int,
        per_building_loss_db: float, b_stride: int, bo_stride: int, blackout_shape_id: int,
    ):
        # Thread (e, i) owns row gain[e, i, :] exclusively to avoid cross-row write races.
        if i >= n_radio:
            return
        if alive[e, i] == wp.uint8(0):
            for j in range(n_radio):
                gain[e, i, j] = 0.0
            return
        xi, yi, zi = pos[e, i, 0], pos[e, i, 1], pos[e, i, 2]
        bo_i = _in_blackout_v67(xi, yi, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id)
        for j in range(n_radio):
            if j == i or alive[e, j] == wp.uint8(0) or bo_i == 1:
                gain[e, i, j] = 0.0
                continue
            xj, yj, zj = pos[e, j, 0], pos[e, j, 1], pos[e, j, 2]
            if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1:
                gain[e, i, j] = 0.0
                continue
            # FP32 ray-vs-obstacle tests must be reciprocal even when the
            # node indices are permuted. Sort by physical endpoint (not i/j)
            # for ALL obstacle modes, including active UavNetSim A2A.
            ax,ay,az=float(xi),float(yi),float(zi)
            bx1,by1,bz1=float(xj),float(yj),float(zj)
            if xi>xj or (xi==xj and (yi>yj or (yi==yj and zi>zj))):
                ax,ay,az=float(xj),float(yj),float(zj)
                bx1,by1,bz1=float(xi),float(yi),float(zi)
            dx, dy, dz = bx1 - ax, by1 - ay, bz1 - az
            dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz))
            n_blocks = int(0)
            a = dx * dx + dy * dy
            roof_db = float(0.0)
            horizontal = wp.sqrt(a)
            for b in range(n_bld):
                bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3]
                if obstacle_model_id == 3:
                    if bh < 0.0:
                        roof_db = wp.max(roof_db, _roof_loss_rect_v250(ax,ay,az,dx,dy,dz,horizontal,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b)))
                    else:
                        roof_db = wp.max(roof_db,1.e6) # invalid cylinder fail closed
                    continue
                if bh < 0.0:
                    if _segment_hits_rect3d_height_v251(ax,ay,az,bx1,by1,bz1,bx,by,br,-bh,_rectangle_height_v251(buildings,e*b_stride+b))!=0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
                    continue
                fx, fy = ax - bx, ay - by
                if a < 1.0e-9:
                    if fx * fx + fy * fy <= br * br and wp.min(zi, zj) <= bh and wp.max(zi, zj) >= 0.0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
                    continue
                bb = 2.0 * (fx * dx + fy * dy)
                cc = fx * fx + fy * fy - br * br
                disc = bb * bb - 4.0 * a * cc
                if disc < 0.0:
                    continue
                sd = wp.sqrt(disc)
                t_lo = wp.max(0.0, wp.min((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                t_hi = wp.min(1.0, wp.max((-bb - sd) / (2.0 * a), (-bb + sd) / (2.0 * a)))
                if t_lo <= t_hi:
                    z_lo, z_hi = az + t_lo * dz, az + t_hi * dz
                    if wp.min(z_lo, z_hi) <= bh and wp.max(z_lo, z_hi) >= 0.0:
                        n_blocks += 1
                        if obstacle_model_id != 1:
                            break
            los_gain = float(G0_1M) / (dist * dist)
            g = los_gain
            if (obstacle_model_id == 0 or obstacle_model_id == 4) and n_blocks > 0:
                g = float(G0_1M) / (dist * dist * dist) * float(EXCESS_NLOS_LIN)
            elif obstacle_model_id == 1 and n_blocks > 0:
                # 10^(-n*L/10) = exp(-ln(10)/10 * n * L), no NLoS double count.
                g = los_gain * wp.exp(-0.2302585092994046 * float(n_blocks) * per_building_loss_db)
            elif obstacle_model_id == 2 and n_blocks > 0:
                g = 0.0
            if obstacle_model_id == 3:
                g = los_gain * wp.exp(-0.2302585092994046 * roof_db)
            gain[e, i, j] = g

    @wp.kernel
    def compute_channel_gain_v67(
        pos: wp.array3d(dtype=wp.float32),
        alive: wp.array2d(dtype=wp.uint8),
        buildings: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32),
        gain: wp.array3d(dtype=wp.float32),
        n_radio: int,
        n_bld: int,
        n_bo: int,
        blackout_r: int,
        grid_w: int,
        cell_size_m: float,
        obstacle_model_id: int,
        per_building_loss_db: float, b_stride: int, bo_stride: int, blackout_shape_id: int,
    ):
        e, i = wp.tid()
        _compute_channel_gain_v67_lane(e, i, pos, alive, buildings, blackout_xy, gain, n_radio, n_bld, n_bo, blackout_r, grid_w, cell_size_m, obstacle_model_id, per_building_loss_db, b_stride, bo_stride, blackout_shape_id)

    @wp.kernel
    def compute_channel_gain_v67_unfailed(
        pos: wp.array3d(dtype=wp.float32),
        alive: wp.array2d(dtype=wp.uint8),
        buildings: wp.array2d(dtype=wp.float32),
        blackout_xy: wp.array2d(dtype=wp.int32),
        gain: wp.array3d(dtype=wp.float32),
        n_radio: int,
        n_bld: int,
        n_bo: int,
        blackout_r: int,
        grid_w: int,
        cell_size_m: float,
        obstacle_model_id: int,
        per_building_loss_db: float, b_stride: int, bo_stride: int, blackout_shape_id: int,
        failed: wp.array(dtype=wp.uint8),
    ):
        e, i = wp.tid()
        if failed[e] == wp.uint8(0):
            _compute_channel_gain_v67_lane(e, i, pos, alive, buildings, blackout_xy, gain, n_radio, n_bld, n_bo, blackout_r, grid_w, cell_size_m, obstacle_model_id, per_building_loss_db, b_stride, bo_stride, blackout_shape_id)


if HAS_WARP:
    @wp.kernel
    def update_radio_blackout_v396(
        pos: wp.array3d(dtype=wp.float32),
        alive: wp.array2d(dtype=wp.uint8),
        blackout_xy: wp.array2d(dtype=wp.int32),
        radio_blackout: wp.array2d(dtype=wp.uint8),
        n_radio: int, n_bo: int, blackout_r: int,
        grid_w: int, cell_size_m: float, bo_stride: int, blackout_shape_id: int,
        failed: wp.array(dtype=wp.uint8),
    ):
        """V395 Neighbor82 only: snapshot blackout at RF time, *not* battery death.

        This distinct MAC gate prevents TX into gain=0. Legacy DSDV/SimPy
        parity kernels do not use the new gate; the array stays zero there.
        """
        e,r=wp.tid()
        if r>=n_radio or failed[e]!=wp.uint8(0):
            return
        if alive[e,r]==wp.uint8(0):
            radio_blackout[e,r]=wp.uint8(0)
            return
        x=pos[e,r,0];y=pos[e,r,1]
        radio_blackout[e,r]=wp.uint8(_in_blackout_v67(
            x,y,grid_w,cell_size_m,blackout_xy,n_bo,blackout_r,
            e*bo_stride,bo_stride,blackout_shape_id))
