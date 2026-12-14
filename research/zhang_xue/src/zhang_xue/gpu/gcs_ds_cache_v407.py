"""V407: one FP32 GCS DS pass shared by V79 reward and V288 Zhang C3 reward."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp, NetworkBuffersV67

if HAS_WARP:
    from .kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404

    @wp.kernel
    def prepare_gcs_ds_cache_v407(
        net:NetworkBuffersV67,step:wp.array(dtype=wp.int32),
        live_tp:wp.array2d(dtype=wp.uint8),
        active_before:wp.array2d(dtype=wp.uint8),
        cache:wp.array3d(dtype=wp.float32),
        logm:float,eta:float,raw_count:int,zhang_max:int,
        blocked:wp.array(dtype=wp.uint8),step_offset:int,
    ):
        e,c=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        active_before[e,c]=live_tp[e,c]
        # Caller specifies pre-increment (+1) or standalone/current (+0) time.
        m=_fuse_uq88_fp32_v404(net,e,6,c,int(step[e])+step_offset,logm,eta,raw_count,zhang_max)
        cache[e,c,0]=m[0]
        cache[e,c,1]=m[1]
        cache[e,c,2]=m[2]

    @wp.kernel
    def snapshot_gcs_tp_v407(live_tp:wp.array2d(dtype=wp.uint8),
                              active_before:wp.array2d(dtype=wp.uint8),
                              blocked:wp.array(dtype=wp.uint8)):
        e,c=wp.tid()
        if blocked[e]!=wp.uint8(0):return
        active_before[e,c]=live_tp[e,c]

    @wp.kernel
    def reset_gcs_ds_cache_v412(
        reset_mask:wp.array(dtype=wp.uint8),
        cache:wp.array3d(dtype=wp.float32),
        active_before:wp.array2d(dtype=wp.uint8),
    ):
        e,c=wp.tid()
        if reset_mask[e]!=wp.uint8(0):
            cache[e,c,0]=0.0
            cache[e,c,1]=0.0
            cache[e,c,2]=1.0
            active_before[e,c]=wp.uint8(0)

def reset_ds_cache_state_v412(world, done_wp):
    """Clear only reset rows of ephemeral GCS DS cache; invalidate tick flag."""
    world._gcs_ds_cache_prepared_for_apply_v407=False
    if ('gcs_ds_cache_v407' in world.buffers and
            'gcs_tp_active_pre_reward_v407' in world.buffers):
        world._launch(reset_gcs_ds_cache_v412,
            (world.envs,int(world.network.dims.num_cells)),[
                done_wp,world.buffers['gcs_ds_cache_v407'],
                world.buffers['gcs_tp_active_pre_reward_v407']])
