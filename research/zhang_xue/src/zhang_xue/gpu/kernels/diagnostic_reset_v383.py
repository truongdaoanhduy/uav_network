"""Selective resets for mission-only diagnostic rows."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    @wp.kernel
    def clear_violations_v383(mask:wp.array(dtype=wp.uint8),counts:wp.array2d(dtype=wp.int32)):
        e,k=wp.tid()
        if mask[e]!=wp.uint8(0):counts[e,k]=0

if HAS_WARP:
    @wp.kernel
    def clear_float_rows_v388(mask:wp.array(dtype=wp.uint8),values:wp.array2d(dtype=wp.float32)):
        e,k=wp.tid()
        if mask[e]!=wp.uint8(0):values[e,k]=0.0

    @wp.kernel
    def clear_byte_rows_v388(mask:wp.array(dtype=wp.uint8),values:wp.array2d(dtype=wp.uint8)):
        e,k=wp.tid()
        if mask[e]!=wp.uint8(0):values[e,k]=wp.uint8(0)

    @wp.kernel
    def copy_unblocked_rows_v395(src:wp.array2d(dtype=wp.float32),
                                  dst:wp.array2d(dtype=wp.float32),
                                  blocked:wp.array(dtype=wp.uint8)):
        e,u=wp.tid()
        if blocked[e]==wp.uint8(0):
            dst[e,u]=src[e,u]

    @wp.kernel
    def clear_float3_rows_v395(mask:wp.array(dtype=wp.uint8),
                                values:wp.array3d(dtype=wp.float32)):
        e,i,j=wp.tid()
        if mask[e]!=wp.uint8(0):values[e,i,j]=0.0


def clear_step_scratch_v395(world,done_wp):
    """Clear only per-step scratch for masked worlds; leave siblings untouched."""
    for name in ('candidates','v_safe','pos_prev_xy'):
        a=world.buffers.get(name)
        if a is not None:
            world._launch(clear_float3_rows_v395,a.shape,[done_wp,a])


if HAS_WARP:
    @wp.kernel
    def reset_observation_rows_v414(selected:wp.array(dtype=wp.uint8),
            obs:wp.array3d(dtype=wp.float32),mask:wp.array3d(dtype=wp.uint8)):
        e,u=wp.tid()
        if selected[e]==wp.uint8(0):return
        for k in range(obs.shape[2]):
            value=float(0.0)
            # Pooled map channels stay zero when pooling is disabled.
            # Enabled pooling overwrites them in the observation kernel.
            if k>=514 and ((k-514)%7)>=5:value=1.0  # absent peer age/distance
            obs[e,u,k]=value
        for k in range(mask.shape[2]):mask[e,u,k]=wp.uint8(0)

    @wp.kernel
    def reset_routing_scratch_v414(selected:wp.array(dtype=wp.uint8),
            mask:wp.array3d(dtype=wp.uint8),dest:wp.array2d(dtype=wp.int32)):
        e,u=wp.tid()
        if selected[e]==wp.uint8(0):return
        for k in range(mask.shape[2]):mask[e,u,k]=wp.uint8(1) if k==0 else wp.uint8(0)
        dest[e,u]=0

    @wp.kernel
    def sync_reset_locks_v414(selected:wp.array(dtype=wp.uint8),
                             failed:wp.array(dtype=wp.uint8),
                             before:wp.array(dtype=wp.uint8),
                             after:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        if selected[e]!=wp.uint8(0):
            before[e]=failed[e]
            after[e]=failed[e]

    @wp.kernel
    def clear_masked_blocked_v399(mask:wp.array(dtype=wp.uint8),
                                  blocked:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        if mask[e]!=wp.uint8(0):
            blocked[e]=wp.uint8(0)
