"""Selective resets for mission-only diagnostic rows."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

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
