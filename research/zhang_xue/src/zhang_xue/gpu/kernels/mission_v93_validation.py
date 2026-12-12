"""Device-side action validation before committing a V80 world transition."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _validate_open_actions(e: int,
        actions: wp.array3d(dtype=wp.float32),
        destinations: wp.array2d(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8),
        safety_reason: wp.array(dtype=wp.uint8),
    ):
        safety_reason[e] = wp.uint8(0)
        for u in range(6):
            d = destinations[e, u]
            if (not wp.isfinite(actions[e,u,0]) or not wp.isfinite(actions[e,u,1])
                    or d < 0 or d > 2):
                failed[e] = wp.uint8(1)
                safety_reason[e] = safety_reason[e] | wp.uint8(16)

    @wp.kernel
    def validate_actions_v93(
        actions: wp.array3d(dtype=wp.float32),
        destinations: wp.array2d(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8),
        safety_reason: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        if failed[e] == wp.uint8(0):
            _validate_open_actions(e, actions, destinations, failed, safety_reason)

    @wp.kernel
    def validate_actions_v246(
        actions: wp.array3d(dtype=wp.float32),
        destinations: wp.array2d(dtype=wp.int32),
        failed: wp.array(dtype=wp.uint8),
        safety_reason: wp.array(dtype=wp.uint8),
        done: wp.array(dtype=wp.uint8),
        blocked: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        if done[e] != wp.uint8(0) or failed[e] != wp.uint8(0):
            blocked[e] = wp.uint8(1)
            return
        _validate_open_actions(e, actions, destinations, failed, safety_reason)
        blocked[e] = failed[e]


    @wp.kernel
    def reject_mac_overflow_v248(
        overflow: wp.array(dtype=wp.uint8),
        blocked: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        reason: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        if blocked[e] == wp.uint8(0) and overflow[e] != wp.uint8(0):
            failed[e] = wp.uint8(1)
            blocked[e] = wp.uint8(1)
            reason[e] = reason[e] | wp.uint8(128)  # incomplete MAC clock window, not a physical violation

    @wp.kernel
    def finalize_rejected_v248(
        reason: wp.array(dtype=wp.uint8),
        reward: wp.array(dtype=wp.float32),
        components: wp.array2d(dtype=wp.float32),
        terminated: wp.array(dtype=wp.uint8),
        truncated: wp.array(dtype=wp.uint8),
        done: wp.array(dtype=wp.uint8),
        termination_reason: wp.array(dtype=wp.uint8),
        disk_penalty: wp.array(dtype=wp.float32),
        intervention: wp.array(dtype=wp.float32),
        unsafe_mask: wp.array2d(dtype=wp.uint8),
        penalty: float,
    ):
        e = wp.tid()
        if (reason[e] & wp.uint8(144)) == wp.uint8(0) or done[e] != wp.uint8(0):
            return
        # The shield never runs on invalid actions or incomplete MAC windows. Publish no geometric
        # intervention/violation for this transition, not stale diagnostics.
        disk_penalty[e] = 0.0
        intervention[e] = 0.0
        for u in range(6):
            unsafe_mask[e, u] = wp.uint8(0)
        for c in range(8):
            components[e, c] = 0.0
        components[e, 4] = -penalty
        reward[e] = -penalty
        terminated[e] = wp.uint8(1)
        truncated[e] = wp.uint8(0)
        done[e] = wp.uint8(1)
        termination_reason[e] = wp.uint8(16) if (reason[e] & wp.uint8(128)) != wp.uint8(0) else wp.uint8(1)

    @wp.kernel
    def post_step_mask_v246(
        blocked: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        blocked_after: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        blocked_after[e] = blocked[e] | failed[e]

    @wp.kernel
    def prepare_reset_masks_v248(
        selected: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        active: wp.array(dtype=wp.uint8),
        refresh_blocked: wp.array(dtype=wp.uint8),
    ):
        e = wp.tid()
        active[e] = wp.uint8(1) if selected[e] != wp.uint8(0) and failed[e] == wp.uint8(0) else wp.uint8(0)
        refresh_blocked[e] = wp.uint8(1) - active[e]

    @wp.kernel
    def finish_reset_outcomes_v246(
        selected: wp.array(dtype=wp.uint8),
        failed: wp.array(dtype=wp.uint8),
        done: wp.array(dtype=wp.uint8),
        terminated: wp.array(dtype=wp.uint8),
        safety_reason: wp.array(dtype=wp.uint8),
        termination_reason: wp.array(dtype=wp.uint8),
        reward: wp.array(dtype=wp.float32),
        components: wp.array2d(dtype=wp.float32),
        disk_penalty: wp.array(dtype=wp.float32),
        penalty: float,
    ):
        e = wp.tid()
        if selected[e] == wp.uint8(0):
            return
        disk_penalty[e] = 0.0
        done[e] = failed[e]
        if failed[e] != wp.uint8(0):
            # Bit 64 describes initialization failure (invalid target count or geometry).
            is_mac_overflow = (safety_reason[e] & wp.uint8(128)) != wp.uint8(0)
            safety_reason[e] = wp.uint8(128) if is_mac_overflow else wp.uint8(64)
            terminated[e] = wp.uint8(1)
            termination_reason[e] = wp.uint8(16) if is_mac_overflow else wp.uint8(1)
            reward[e] = -penalty
            components[e, 4] = -penalty
