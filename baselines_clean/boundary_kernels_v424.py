"""V424 attempted boundary violations, measured before the hard position clamp."""
import warp as wp


@wp.kernel
def capture_boundary_attempt_v424(
    positions: wp.array3d(dtype=wp.float32),
    candidates: wp.array3d(dtype=wp.float32),
    battery: wp.array2d(dtype=wp.float32),
    blocked: wp.array(dtype=wp.uint8), failed: wp.array(dtype=wp.uint8),
    attempts: wp.array2d(dtype=wp.uint8), dt_s: float,
):
    e, u = wp.tid()
    attempts[e, u] = wp.uint8(0)
    if blocked[e] != wp.uint8(0) or failed[e] != wp.uint8(0) or battery[e, u] <= 0.0:
        return
    x = positions[e, u, 0] + candidates[e, u, 0] * dt_s
    y = positions[e, u, 1] + candidates[e, u, 1] * dt_s
    if x < 0.0 or x > 1000.0 or y < 0.0 or y > 1000.0:
        attempts[e, u] = wp.uint8(1)


@wp.kernel
def restore_full_battery_v424(
    battery: wp.array2d(dtype=wp.float32),
    battery_comp: wp.array2d(dtype=wp.float32),
    radio_alive: wp.array2d(dtype=wp.uint8),
    blocked: wp.array(dtype=wp.uint8),
    e_max_j: float,
):
    e, u = wp.tid()
    if blocked[e] != wp.uint8(0):
        return
    battery[e, u] = e_max_j
    battery_comp[e, u] = 0.0
    radio_alive[e, u] = wp.uint8(1)


@wp.kernel
def apply_boundary_attempt_penalty_v424(
    attempts: wp.array2d(dtype=wp.uint8),
    blocked: wp.array(dtype=wp.uint8), reward: wp.array(dtype=wp.float32),
    components: wp.array2d(dtype=wp.float32), safety: wp.array(dtype=wp.uint8),
    violations: wp.array2d(dtype=wp.int32), omega4: float,
):
    e = wp.tid()
    if blocked[e] != wp.uint8(0):
        return
    count = int(0)
    for u in range(6):
        count += int(attempts[e, u])
    # The parent endpoint kernel has just zeroed its OOB counter. Positions
    # are clamped inside the AoI in V424, so these are the only OOB penalties.
    violations[e, 2] = count
    if count > 0:
        delta = -omega4 * float(count)
        reward[e] += delta
        components[e, 4] += delta
        safety[e] = safety[e] | wp.uint8(1)
