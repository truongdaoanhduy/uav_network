"""V387 Neighbor82 opt-in: finite GCS-delivered DS ignorance improvement.

Reward shaping uses the *GCS received* ledger, not oracle team observations or
raw packet counts. Per-cell minimum uncertainty is monotone through one episode
and resets selectively, so repeated HELLO/gossip/hover cannot mint credits.
Legacy V364 raw-count scores remain measured for external diagnostics.
"""
from __future__ import annotations
import numpy as np
import torch
from zhang_xue.gpu.state_v67 import wp,NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79


@wp.kernel
def reset_gcs_info_v387(done:wp.array(dtype=wp.uint8),
                       minimum:wp.array2d(dtype=wp.float32),
                       delta:wp.array2d(dtype=wp.float32)):
    e,c=wp.tid()
    if done[e]!=wp.uint8(0):
        minimum[e,c]=1.0
        delta[e,c]=0.0


@wp.kernel
def update_gcs_info_v387(s:NetworkBuffersV67,d:SimDimsV67,
         minimum:wp.array2d(dtype=wp.float32),
         delta:wp.array2d(dtype=wp.float32),
         logmf:float,logme:float,raw_count:int,zhang_max:int):
    e,c=wp.tid()
    p=float(0.0)
    n=float(0.0)
    factor=1.0 if raw_count!=0 else 1.0/256.0
    for org in range(d.n_uav):
        if s.ledger_gen[e,d.gcs_id,org,c]>=0:
            pc=float(s.ledger_pos[e,d.gcs_id,org,c])*factor
            nc=float(s.ledger_neg[e,d.gcs_id,org,c])*factor
            if zhang_max!=0:
                p=wp.max(p,pc)
                n=wp.max(n,nc)
            else:
                p+=pc
                n+=nc
    u=_ds_v79(p,n,logmf,logme)[2]
    was=minimum[e,c]
    now=wp.min(was,u)
    delta[e,c]=wp.max(0.0,was-now)
    minimum[e,c]=now


def gcs_information_gain_v387(world)->torch.Tensor:
    """Per-world nonnegative DS gain; max 400 units per 400-cell episode."""
    if not world.params.network_information_gain_reward_v387:
        raise ValueError('GCS information shaping is disabled in this ablation')
    b=world.buffers
    world._launch(update_gcs_info_v387,(world.envs,400),[
        world.network.state,world.network.dims,b['gcs_min_u_v387'],
        b['gcs_info_delta_v387'],float(world.logmf),float(world.logme),
        int(world.params.static_raw_count),int(world.params.zhang_max_fusion_v364)])
    value=np.sum(b['gcs_info_delta_v387'].numpy().astype(np.float64),axis=1)
    return torch.as_tensor(value,dtype=torch.float32)
