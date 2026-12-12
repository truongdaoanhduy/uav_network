"""Explicit queue metadata flags; no change to the Warp struct ABI.

Runtime permits at most 30 UAVs plus one GCS, so node bits occupy 0..30.
Bit 31 distinguishes a one-hop forbidden-node mask from ordinary DSDV
visited history. Never infer this flag from the set of visited node bits.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    ONE_HOP_VISITED_FLAG = wp.constant(wp.uint32(0x80000000))
