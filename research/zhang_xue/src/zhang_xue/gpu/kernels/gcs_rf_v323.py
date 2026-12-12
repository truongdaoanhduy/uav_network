"""V323 GCS RF antenna coordinates only; keeps mission GCS at original (0,0,0).

The pinned UavNetSim Channel/A2A uses endpoint XYZ for gain and building LOS.
There is no built-in GroundStation in source. Do not change the mission's
logical GCS position, targets, launch mask or learning observation.
"""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
if HAS_WARP:
    @wp.kernel
    def build_rf_positions_v323(
        logical_positions:wp.array3d(dtype=wp.float32),
        rf_positions:wp.array3d(dtype=wp.float32),
        gcs_antenna_offset_m:float,
    ):
        e,r=wp.tid()
        for j in range(3):
            rf_positions[e,r,j]=logical_positions[e,r,j]
        if r == logical_positions.shape[1]-1:
            rf_positions[e,r,2]=logical_positions[e,r,2]+gcs_antenna_offset_m
