"""V421 evaluation-only sensor: physical slot e, independent seed with logical slot 0.

Copied from V420 sensing without changing visibility, detection or fusion. Only
RNG world identity is fixed to the canonical single-world case. Source remains
in the frozen V420 tree and serial/batched trajectory tests compare both paths.
"""
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import (
    GRID, _mission_seed_salt_v249, _sensor_uniform_v249, _mix_seed_v103,
    _segment_hits_rect_xy_v234, _segment_hits_rect3d_height_v251,
    _rectangle_height_v251, _segment_hits_cylinder_3d_v79,
)

wp.set_module_options({'enable_backward': False})

@wp.func
def _sense_visible_lane_v421(
    e: int, u: int, counter_rng: int,
    net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
    truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
    ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
    unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
    b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int, seed: int, pd: float, pf: float, eta: float,
    static_raw_count: int, cooldown_steps: int, fov_radius_m: float,
):
    if (failed[e] != wp.uint8(0) or battery[e, u] <= 0.0
            or unsafe_mask[e, u] != wp.uint8(0) or net.overflow[e] != wp.uint8(0)):
        return
    x = pos[e, u, 0]
    y = pos[e, u, 1]
    # A drone already outside the modeled AoI must not observe border
    # cells from across the invisible outer boundary in no-shield mode.
    if x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0:
        return
    z = pos[e, u, 2]
    cx = wp.clamp(int(wp.floor(x / 50.0)), 0, GRID - 1)
    cy = wp.clamp(int(wp.floor(y / 50.0)), 0, GRID - 1)
    t = int(ep_step[e]) + 1
    rng = wp.uint32(0)
    salt = wp.uint64(0)
    if counter_rng != 0:
        salt = _mission_seed_salt_v249(seed)
    else:
        rng = wp.uint32(seed) ^ (wp.uint32(0) * wp.uint32(-1640531535)) ^ (wp.uint32(ep_id[e]) * wp.uint32(11939)) ^ (wp.uint32(u) * wp.uint32(131)) ^ (wp.uint32(t) * wp.uint32(1013))
    span = int(wp.ceil(fov_radius_m / 50.0))
    for i in range(2 * span + 1):
        for j in range(2 * span + 1):
            ix = cx + i - span
            iy = cy + j - span
            if ix < 0 or iy < 0 or ix >= GRID or iy >= GRID:
                continue
            cell_x = (float(ix) + 0.5) * 50.0
            cell_y = (float(iy) + 0.5) * 50.0
            ddx = cell_x - x
            ddy = cell_y - y
            if ddx * ddx + ddy * ddy > fov_radius_m * fov_radius_m:
                continue
            blocked = int(0)
            for k in range(n_b):
                bx = b[e * b_stride + k, 0]
                by = b[e * b_stride + k, 1]
                br = b[e * b_stride + k, 2]
                bh = b[e * b_stride + k, 3]
                if bh < 0.0:
                    if _segment_hits_rect_xy_v234(cell_x,cell_y,cell_x,cell_y,bx,by,br,-bh)!=0:
                        blocked=1
                        break
                    if _segment_hits_rect3d_height_v251(x,y,z,cell_x,cell_y,0.0,bx,by,br,-bh,_rectangle_height_v251(b,e*b_stride+k))!=0:
                        blocked=1
                        break
                else:
                    if (cell_x - bx) * (cell_x - bx) + (cell_y - by) * (cell_y - by) <= br * br:
                        blocked = 1
                        break
                    if _segment_hits_cylinder_3d_v79(x, y, z, cell_x, cell_y, 0.0, bx, by, br, bh) != 0:
                        blocked = 1
                        break
            if blocked != 0:
                continue
            cid = iy * GRID + ix
            # Reuse provenance-local last ACCEPTED observation tick. A
            # suppressed revisit changes neither DS counts nor timestamps.
            if cooldown_steps > 0:
                last_accept = int(net.ledger_gen[e, u, u, cid])
                if last_accept >= 0 and t - last_accept < cooldown_steps:
                    continue
            q = wp.float32(pd) if truth[e, cid] != wp.uint8(0) else wp.float32(pf)
            # Same visible cell, tick, origin and map seed use the same draw across policies.
            # Occlusion and cooldown decisions for other cells cannot shift this stream.
            draw = _sensor_uniform_v249(salt, 0, int(ep_id[e]), u, t, cid) if counter_rng != 0 else wp.randf(wp.rand_init(_mix_seed_v103(int(rng ^ (wp.uint32(cid)*wp.uint32(-2048144777))))))
            detected = draw < q
            if static_raw_count != 0:
                np_v = int(net.ledger_pos[e, u, u, cid])
                nn_v = int(net.ledger_neg[e, u, u, cid])
                if detected:
                    np_v = wp.min(65535, np_v + 1)
                else:
                    nn_v = wp.min(65535, nn_v + 1)
                net.ledger_pos[e, u, u, cid] = wp.uint16(np_v)
                net.ledger_neg[e, u, u, cid] = wp.uint16(nn_v)
                net.ledger_gen[e, u, u, cid] = wp.int16(t)
                net.ledger_rx_age_s[e,u,u,cid]=wp.float32(0.0)
                continue
            old_t = int(net.ledger_gen[e, u, u, cid])
            p = float(net.ledger_pos[e, u, u, cid]) / 256.0
            n = float(net.ledger_neg[e, u, u, cid]) / 256.0
            if old_t >= 0 and t > old_t:
                decay = wp.exp(-eta * float(t - old_t))
                p = p * decay
                n = n * decay
            if detected:
                p = p + 1.0
            else:
                n = n + 1.0
            net.ledger_pos[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(p * 256.0)), 0, 65535))
            net.ledger_neg[e, u, u, cid] = wp.uint16(wp.clamp(int(wp.round(n * 256.0)), 0, 65535))
            net.ledger_gen[e, u, u, cid] = wp.int16(t)


@wp.kernel
def sense_independent_v421(
    net: NetworkBuffersV67, pos: wp.array3d(dtype=wp.float32),
    truth: wp.array2d(dtype=wp.uint8), ep_step: wp.array(dtype=wp.int32),
    ep_id: wp.array(dtype=wp.int32), battery: wp.array2d(dtype=wp.float32),
    unsafe_mask: wp.array2d(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
    b: wp.array2d(dtype=wp.float32), n_b: int, b_stride: int,
    seeds: wp.array(dtype=wp.int32), pd: float, pf: float, eta: float,
    static_raw_count: int, cooldown_steps: int, fov_radius_m: float, counter_rng: int,
):
    e, u = wp.tid()
    _sense_visible_lane_v421(e, u, counter_rng, net, pos, truth, ep_step, ep_id,
        battery, unsafe_mask, failed, b, n_b, b_stride, seeds[e], pd, pf, eta,
        static_raw_count, cooldown_steps, fov_radius_m)
