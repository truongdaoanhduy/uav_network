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
    def clear_masked_blocked_v399(mask:wp.array(dtype=wp.uint8),
                                  blocked:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        if mask[e]!=wp.uint8(0):
            blocked[e]=wp.uint8(0)
