"""V373 opt-in GCS HELLO RF set before DSDV reset warmup AND before every MAC step.

The 7th radio (GCS) has its own HELLO sender. Previous V372 raised
only 6 UAV HELLO power heads, leaving GCS HELLO at 0.1W.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,NetworkBuffersV67,SimDimsV67,wp
if HAS_WARP:
    @wp.kernel
    def set_gcs_hello_power_v373(s:NetworkBuffersV67,d:SimDimsV67,
                                  blocked:wp.array(dtype=wp.uint8),power_w:float):
        e=wp.tid()
        if blocked[e]==wp.uint8(0):
            s.hello_power_setting[e,d.gcs_id]=power_w
