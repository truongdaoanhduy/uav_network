"""Masked one-hop routing mask: skip non-reset envs in CUDA observation refresh."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67,SimDimsV67
if HAS_WARP:
    from scripts.gpu.one_hop_world_v365 import _one_hop_allowed_v365

    @wp.kernel
    def mask_one_hop_masked_v409(s:NetworkBuffersV67,d:SimDimsV67,
            mission_mask:wp.array3d(dtype=wp.uint8),
            out:wp.array3d(dtype=wp.uint8),only_mask:wp.array(dtype=wp.uint8)):
        e,u=wp.tid()
        if only_mask[e]==wp.uint8(0):return
        out[e,u,0]=wp.uint8(1)
        for neighbor in range(6):
            out[e,u,neighbor+1]=wp.uint8(1) if _one_hop_allowed_v365(
                s,d,e,u,neighbor,mission_mask) else wp.uint8(0)
        out[e,u,7]=wp.uint8(1) if _one_hop_allowed_v365(
            s,d,e,u,d.gcs_id,mission_mask) else wp.uint8(0)
