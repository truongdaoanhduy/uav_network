"""V421 includes tangent/outward boundary contact; strict-interior exits retain V420 semantics."""
import warp as wp
from zhang_xue.gpu.kernels.rect_geometry_v234 import _segment_hits_rect_xy_v234


@wp.kernel
def extra_swept_closed_contact_v421(pos: wp.array3d(dtype=wp.float32), pos_prev_xy: wp.array3d(dtype=wp.float32), battery: wp.array2d(dtype=wp.float32), buildings: wp.array2d(dtype=wp.float32), n_buildings: int, b_stride: int, safe_distance: float, reward: wp.array(dtype=wp.float32), components: wp.array2d(dtype=wp.float32), safety_reason: wp.array(dtype=wp.uint8), violation_counts: wp.array2d(dtype=wp.int32), blocked: wp.array(dtype=wp.uint8), omega3: float):
    """Optional continuous straight-segment violations not caught by Zhang's endpoint penalty.

        Uses exact saved positions before motion; works after boundary clamps or
        when battery depletion resets velocity at the end of this tick. An added violation is never double-counted
        when the original endpoint is already violating the same constraint.
        No collision avoidance or trajectory adjustment is performed.
        """
    e = wp.tid()
    if blocked[e] != wp.uint8(0):
        return
    extra_building = int(0)
    extra_pair = int(0)
    endpoint_mask = int(0)
    swept_mask = int(0)
    for i in range(6):
        if battery[e, i] <= 0.0:
            continue
        x1 = pos[e, i, 0]
        y1 = pos[e, i, 1]
        x0 = pos_prev_xy[e, i, 0]
        y0 = pos_prev_xy[e, i, 1]
        end_inside_any = int(0)
        crossed_any = int(0)
        for k in range(n_buildings):
            idx = e * b_stride + k if b_stride > 0 else k
            cx = buildings[idx, 0]
            cy = buildings[idx, 1]
            hx = buildings[idx, 2]
            fourth = buildings[idx, 3]
            if fourth < 0.0:
                hy = -fourth
                if wp.abs(x1 - cx) <= hx and wp.abs(y1 - cy) <= hy:
                    end_inside_any = 1
                if wp.abs(x0 - cx) > hx or wp.abs(y0 - cy) > hy:
                    if _segment_hits_rect_xy_v234(x0, y0, x1, y1, cx, cy, hx, hy) != 0:
                        crossed_any = 1
                elif wp.abs(x0 - cx) >= hx or wp.abs(y0 - cy) >= hy:
                    crossed_any = 1
            else:
                r2 = hx * hx
                eps = 1.0e-5 * wp.max(1.0, r2)
                dx1 = x1 - cx
                dy1 = y1 - cy
                if dx1 * dx1 + dy1 * dy1 <= r2:
                    end_inside_any = 1
                dx0 = x0 - cx
                dy0 = y0 - cy
                d0_sq = dx0 * dx0 + dy0 * dy0
                if d0_sq > r2 + eps:
                    dx = x1 - x0
                    dy = y1 - y0
                    denom = dx * dx + dy * dy
                    t = float(0.0)
                    if denom > 1e-12:
                        t = wp.clamp(-(dx0 * dx + dy0 * dy) / denom, 0.0, 1.0)
                    px = dx0 + t * dx
                    py = dy0 + t * dy
                    if px * px + py * py <= r2 + eps:
                        crossed_any = 1
                elif d0_sq >= r2 - eps:
                    crossed_any = 1
        if end_inside_any == 0 and crossed_any != 0:
            extra_building += 1
    safe2 = safe_distance * safe_distance
    for i in range(6):
        alive_i = battery[e, i] > 0.0
        for j in range(i + 1, 6):
            alive_j = battery[e, j] > 0.0
            if not (alive_i and alive_j):
                continue
            end_dx = pos[e, i, 0] - pos[e, j, 0]
            end_dy = pos[e, i, 1] - pos[e, j, 1]
            if end_dx * end_dx + end_dy * end_dy < safe2:
                if alive_i:
                    endpoint_mask = endpoint_mask | 1 << i
                if alive_j:
                    endpoint_mask = endpoint_mask | 1 << j
                continue
            start_dx = pos_prev_xy[e, i, 0] - pos_prev_xy[e, j, 0]
            start_dy = pos_prev_xy[e, i, 1] - pos_prev_xy[e, j, 1]
            mov_dx = end_dx - start_dx
            mov_dy = end_dy - start_dy
            start_d2 = start_dx * start_dx + start_dy * start_dy
            if start_d2 < safe2 and start_dx * mov_dx + start_dy * mov_dy >= 0.0:
                continue
            denom = mov_dx * mov_dx + mov_dy * mov_dy
            t = float(0.0)
            if denom > 1e-12:
                t = wp.clamp(-(start_dx * mov_dx + start_dy * mov_dy) / denom, 0.0, 1.0)
            mdx = start_dx + t * mov_dx
            mdy = start_dy + t * mov_dy
            if mdx * mdx + mdy * mdy < safe2:
                if alive_i:
                    swept_mask = swept_mask | 1 << i
                if alive_j:
                    swept_mask = swept_mask | 1 << j
    for i in range(6):
        bit = 1 << i
        if swept_mask & bit != 0 and endpoint_mask & bit == 0:
            extra_pair += 1
    if extra_building != 0:
        violation_counts[e, 0] = violation_counts[e, 0] + extra_building
    if extra_pair != 0:
        violation_counts[e, 1] = violation_counts[e, 1] + extra_pair
    if extra_building != 0 or extra_pair != 0:
        safety_reason[e] = safety_reason[e] | wp.uint8((2 if extra_building != 0 else 0) | (4 if extra_pair != 0 else 0))
        dr = -omega3 * float(extra_building + extra_pair)
        components[e, 4] = components[e, 4] + dr
        reward[e] = reward[e] + dr
