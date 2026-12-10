"""Selective resets for mission-only diagnostic rows."""
from zhang_xue.gpu.state_v67 import wp

@wp.kernel
def clear_violations_v383(mask:wp.array(dtype=wp.uint8),counts:wp.array2d(dtype=wp.int32)):
    e,k=wp.tid()
    if mask[e]!=wp.uint8(0):counts[e,k]=0
