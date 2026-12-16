"""Terminal-only local/GCS information gap using the production FP32 DS fusion."""
from zhang_xue.gpu.state_v67 import HAS_WARP,wp,NetworkBuffersV67
if HAS_WARP:
    from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404

    @wp.kernel
    def capture_ds_gap_v420(net:NetworkBuffersV67,done:wp.array(dtype=wp.uint8),
        step:wp.array(dtype=wp.int32),truth:wp.array2d(dtype=wp.uint8),
        out:wp.array2d(dtype=wp.float32),logm:float,eta:float,raw:int,zhang_max:int,
        threshold:float,uncertainty_ceiling:float):
        e=wp.tid()
        if done[e]==wp.uint8(0):return
        found=float(0.0);local_u=float(0.0);gcs_found=float(0.0)
        for c in range(400):
            any_found=int(0)
            for u in range(6):
                m=_fuse_uq88_fp32_v404(net,e,u,c,int(step[e]),logm,eta,raw,zhang_max)
                local_u+=m[2]/6.0
                if truth[e,c]!=wp.uint8(0) and m[0]>=threshold and m[2]<=uncertainty_ceiling:
                    any_found=1
            found+=float(any_found)
            g=_fuse_uq88_fp32_v404(net,e,6,c,int(step[e]),logm,eta,raw,zhang_max)
            if truth[e,c]!=wp.uint8(0) and g[0]>=threshold and g[2]<=uncertainty_ceiling:gcs_found+=1.0
        out[e,0]=found
        out[e,1]=local_u
        out[e,2]=found-gcs_found
