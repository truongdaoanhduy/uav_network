"""Valid unknown/absent defaults for the first selective observation call."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
if HAS_WARP:
    @wp.kernel
    def initialize_masked_scratch_v420(out:wp.array3d(dtype=wp.float32),width:int,unknown:int):
        e,u,c=wp.tid()
        out[e,u,c]=1.0 if c%width==unknown else 0.0
