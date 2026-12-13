"""GCS-delivered DS information gain; on-device, idempotent per (episode, tick)."""
from __future__ import annotations
import torch
from zhang_xue.gpu.state_v67 import HAS_WARP,wp

if HAS_WARP:
    from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
    from zhang_xue.gpu.kernels.mission_v79_fusion_v395 import _fuse_uq88_v364

    @wp.kernel
    def reset_gcs_info_v387(done:wp.array(dtype=wp.uint8),
                           minimum:wp.array2d(dtype=wp.float32),
                           delta:wp.array2d(dtype=wp.float32)):
        e,c=wp.tid()
        if done[e]!=wp.uint8(0):
            minimum[e,c]=1.0
            delta[e,c]=0.0

    @wp.kernel
    def reset_gcs_info_frozen_v407(done:wp.array(dtype=wp.uint8),
            frozen:wp.array2d(dtype=wp.uint8)):
        e,c=wp.tid()
        if done[e]!=wp.uint8(0):
            frozen[e,c]=wp.uint8(0)

    @wp.kernel
    def _reset_gcs_info_cache_v395(done:wp.array(dtype=wp.uint8),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32)):
        e=wp.tid()
        if done[e]!=wp.uint8(0):
            last_ep[e]=-1
            last_step[e]=-1

    @wp.kernel
    def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
            ep:wp.array(dtype=wp.int32),step:wp.array(dtype=wp.int32),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32),
            minimum:wp.array2d(dtype=wp.float32),delta:wp.array2d(dtype=wp.float32),
            logmf:wp.float64,logme:wp.float64,eta:float,raw_count:int,zhang_max:int,
            failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
            post_blocked:wp.array(dtype=wp.uint8)):
        e,c=wp.tid()
        # Per-call output must be cleared even for an idempotent already-visited
        # (episode,tick); otherwise the same gain can be returned twice.
        delta[e,c]=0.0
        if last_ep[e]==ep[e] and last_step[e]==step[e]:
            return
        if (failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0) or
            post_blocked[e]!=wp.uint8(0) or s.overflow[e]!=wp.uint8(0)):
            return
        u=_fuse_uq88_v364(s,e,d.gcs_id,c,int(step[e]),logmf,logme,eta,raw_count,zhang_max)[2]
        was=minimum[e,c]
        now=wp.min(was,u)
        delta[e,c]=wp.max(0.0,was-now)
        minimum[e,c]=now

    @wp.kernel
    def update_gcs_info_freeze_v401(s:NetworkBuffersV67,d:SimDimsV67,
            ep:wp.array(dtype=wp.int32),step:wp.array(dtype=wp.int32),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32),
            minimum:wp.array2d(dtype=wp.float32),delta:wp.array2d(dtype=wp.float32),
            logmf:wp.float64,logme:wp.float64,eta:float,raw_count:int,zhang_max:int,
            failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
            post_blocked:wp.array(dtype=wp.uint8),ever_confirmed:wp.array2d(dtype=wp.uint8),
            frozen:wp.array2d(dtype=wp.uint8)):
        e,c=wp.tid()
        delta[e,c]=0.0
        if last_ep[e]==ep[e] and last_step[e]==step[e]:return
        if (failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0) or
            post_blocked[e]!=wp.uint8(0) or s.overflow[e]!=wp.uint8(0)):
            return
        # Freeze is latched only AFTER paying the confirming tick's gain.
        # A minimum uncertainty <1 also occurs on unconfirmed tick 1.
        if frozen[e,c]!=wp.uint8(0):
            if ever_confirmed[e,c]==wp.uint8(0):
                # D3-07: rebase to the CURRENT DS uncertainty on unlatch.
                # Clearing frozen without rebasing minimum cannot re-credit evidence.
                minimum[e,c]=_fuse_uq88_v364(s,e,d.gcs_id,c,int(step[e]),logmf,logme,eta,raw_count,zhang_max)[2]
                frozen[e,c]=wp.uint8(0)
            return
        u=_fuse_uq88_v364(s,e,d.gcs_id,c,int(step[e]),logmf,logme,eta,raw_count,zhang_max)[2]
        was=minimum[e,c]
        now=wp.min(was,u)
        delta[e,c]=wp.max(0.0,was-now)
        minimum[e,c]=now
        if ever_confirmed[e,c]!=wp.uint8(0):
            frozen[e,c]=wp.uint8(1)

    @wp.kernel
    def _mark_gcs_info_step_v395(ep:wp.array(dtype=wp.int32),step:wp.array(dtype=wp.int32),
            last_ep:wp.array(dtype=wp.int32),last_step:wp.array(dtype=wp.int32),
            failed:wp.array(dtype=wp.uint8),blocked:wp.array(dtype=wp.uint8),
            post_blocked:wp.array(dtype=wp.uint8),overflow:wp.array(dtype=wp.uint8)):
        e=wp.tid()
        # Only a completed update can claim idempotence for this (episode,tick).
        # Invalid worlds must be retryable if the blocking flag clears in this tick.
        if (failed[e]!=wp.uint8(0) or blocked[e]!=wp.uint8(0) or
            post_blocked[e]!=wp.uint8(0) or overflow[e]!=wp.uint8(0)):
            return
        last_ep[e]=ep[e]
        last_step[e]=step[e]


    def gcs_information_gain_v387(world,*,freeze_confirmed_targets_v401:bool=False)->torch.Tensor:
        if not world.params.network_information_gain_reward_v387:
            raise ValueError('GCS information shaping disabled')
        b=world.buffers
        cells=int(world.network.dims.num_cells)
        if any(b[k].shape!=(world.envs,cells) for k in ('gcs_min_u_v387','gcs_info_delta_v387')):
            raise ValueError('GCS information buffers do not match network grid')
        if type(freeze_confirmed_targets_v401) is not bool:
            raise TypeError('freeze_confirmed_targets_v401 must be bool')
        use_fp32=bool(world.logmf==world.logme)
        if use_fp32:
            from zhang_xue.gpu.kernels.ds_fp32_obs_v404 import (
                update_gcs_info_fp32_v404,update_gcs_info_freeze_fp32_v404)
            kernel=(update_gcs_info_freeze_fp32_v404 if freeze_confirmed_targets_v401
                    else update_gcs_info_fp32_v404)
        else:
            kernel=(update_gcs_info_freeze_v401 if freeze_confirmed_targets_v401
                    else update_gcs_info_v387)
        extras=([(b['gcs_tp_active'] if getattr(world.params,'enable_tp_unlatch',False) else b['gcs_tp']),b['gcs_info_frozen_v407']] if freeze_confirmed_targets_v401 else [])
        world._launch(kernel,(world.envs,cells),[
            world.network.state,world.network.dims,b['episode_id'],b['episode_step'],
            b['gcs_info_last_ep_v387'],b['gcs_info_last_step_v387'],
            b['gcs_min_u_v387'],b['gcs_info_delta_v387'],
            *([float(world.logmf)] if use_fp32 else [float(world.logmf),float(world.logme)]),
            float(world.params.ds_aoi_eta),
            int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364),
            b['failed'],b['step_blocked'],b['post_step_blocked'],*extras])
        world._launch(_mark_gcs_info_step_v395,world.envs,[
            b['episode_id'],b['episode_step'],b['gcs_info_last_ep_v387'],b['gcs_info_last_step_v387'],
            b['failed'],b['step_blocked'],b['post_step_blocked'],world.network.data['overflow']])
        return wp.to_torch(b['gcs_info_delta_v387']).sum(dim=1,dtype=torch.float32)

else:
    def gcs_information_gain_v387(*args,**kwargs):
        raise RuntimeError('GCS information gain requires NVIDIA Warp')
