"""Zhang Eq.(26) native-cell F/U from *private* per-UAV DS evidence.

The full 20x20 DS ledger is unchanged. No global/GCS map and no pooling.
The same Warp DS fusion function and parameters as V79 observation kernel
are used, so this works identically on CPU-Warp and CUDA-Warp worlds.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import wp, HAS_WARP, NetworkBuffersV67
from zhang_xue.gpu.kernels.mission_v79_kernels import _fuse_uq88_v364

if HAS_WARP:
    @wp.kernel
    def _native_cell_local_fu_v280(
        net: NetworkBuffersV67,
        pos: wp.array3d(dtype=wp.float32),
        battery: wp.array2d(dtype=wp.float32),
        ep_step: wp.array(dtype=wp.int32),
        out: wp.array3d(dtype=wp.float32),
        logmf: wp.float64, logme: wp.float64, eta: float, static_raw_count: int,
        outside_is_unknown: int, zhang_max: int,
    ):
        e, u = wp.tid()
        if battery[e,u]<=0.0:
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Under V284 no-shield, UAVs can leave 1km^2. Do not alias an
        # out-of-domain location to a border DS cell that was never observed.
        if outside_is_unknown != 0 and (
            pos[e,u,0] < 0.0 or pos[e,u,0] > 1000.0
            or pos[e,u,1] < 0.0 or pos[e,u,1] > 1000.0
        ):
            out[e,u,0]=0.0
            out[e,u,1]=1.0
            return
        # Exactly same cell convention as V79/V278 (50m cells, bounds [0,19]).
        cx = int(wp.clamp(wp.floor(pos[e, u, 0] / 50.0), 0.0, 19.0))
        cy = int(wp.clamp(wp.floor(pos[e, u, 1] / 50.0), 0.0, 19.0))
        cid = cy * 20 + cx
        mass = _fuse_uq88_v364(
            net, e, u, cid, int(ep_step[e]),
            logmf, logme, eta, static_raw_count, zhang_max,
        )
        out[e, u, 0] = mass[0]  # F: target-present mass
        out[e, u, 1] = mass[2]  # U: unresolved mass


def local_ds_from_world_v280(world, *, learner_device: str, only_mask_u8=None):
    """Return (E,6,2) native F/U on learner device. Persistent tiny scratch.

    No host readback of the DS ledger, no lookahead truth, no network oracle.
    """
    import torch

    if not HAS_WARP:
        raise RuntimeError("NVIDIA Warp is required for local DS extraction")
    expected_raw_dim = 514 + (35 if world.params.obs_schema_v2 else 0)
    if int(world.buffers["obs"].shape[-1]) != expected_raw_dim:
        raise ValueError("Zhang local DS raw observation schema mismatch")
    # Native-cell DS uses only the receiver-private ledger, not V89 HELLO
    # peer telemetry. Valid for both source-sized 90B and extended 110B HELLO.
    buf = getattr(world, "_zhang_local_ds_scratch_v280", None)
    if buf is None:
        buf = wp.zeros((world.envs, 6, 2), dtype=wp.float32, device=world.device)
        if only_mask_u8 is not None:
            from zhang_xue.gpu.masked_scratch_v420 import initialize_masked_scratch_v420
            world._launch(initialize_masked_scratch_v420,tuple(buf.shape),[buf,2,1])
        world._zhang_local_ds_scratch_v280 = buf
    use_fp32=bool(world.logmf==world.logme)
    if use_fp32:
        from zhang_xue.gpu.kernels.ds_fp32_obs_v404 import _native_cell_local_fu_fp32_v404
    kernel=(_native_cell_local_fu_fp32_v404 if use_fp32 else _native_cell_local_fu_v280)
    if only_mask_u8 is not None:
        if not use_fp32:
            raise ValueError('Masked local DS requires symmetric FP32 prior')
        from zhang_xue.gpu.kernels.ds_fp32_obs_v404 import _native_cell_local_fu_fp32_masked_v409
        kernel=_native_cell_local_fu_fp32_masked_v409
    world._launch(kernel, (world.envs, 6), [
        world.network.state, world.buffers["positions"],world.buffers["battery"],
        world.buffers["episode_step"], buf,
        *([float(world.logmf)] if use_fp32 else [float(world.logmf),float(world.logme)]),
        float(world.params.ds_aoi_eta), int(world.params.static_raw_count),
        int(getattr(world.params,"zhang_reward_no_shield",False)),
        int(world.params.zhang_max_fusion_v364),
        *([only_mask_u8] if only_mask_u8 is not None else []),
    ])
    return wp.to_torch(buf).to(device=learner_device, dtype=torch.float32,copy=(only_mask_u8 is None))
