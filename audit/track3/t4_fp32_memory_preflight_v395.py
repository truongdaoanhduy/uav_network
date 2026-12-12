#!/usr/bin/env python3
"""Safe exact tensor-layout budget for V394 Track3, never allocates 1M buffer.

Replay and radio SoA are exact sizeof() layout calculations. Driver, Warp
kernel JIT scratch, buffers, model activations and allocator fragmentation are
NOT measured here; add an explicit safety reserve and require live mem_get_info.
"""
from __future__ import annotations
import argparse,json,math
from baselines_clean.gpu_ring_replay_1m_fp32 import estimate_vram_bytes
from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67


def estimate_track3_fp32(*,envs:int=1024,T:int=977,batch:int=2048,
                           n:int=6,obs_dim:int=90,cont_dim:int=4,
                           boundary_cap:int=32768,q_cap:int=200,
                           reserve_gib:float=3.0)->dict:
    if any(type(x) is not int for x in (envs,T,batch,n,obs_dim,cont_dim,boundary_cap,q_cap)):
        raise TypeError('dimensions must be integers')
    if min(envs,T,batch,n,obs_dim,cont_dim,boundary_cap,q_cap)<=0 or boundary_cap<envs:
        raise ValueError('dimensions positive and boundary_cap>=envs')
    if type(reserve_gib) not in (int,float) or not math.isfinite(reserve_gib) or reserve_gib<0:
        raise ValueError('reserve_gib must be finite nonnegative')
    replay=estimate_vram_bytes(num_envs=envs,time_capacity=T,num_agents=n,
                               obs_dim=obs_dim,cont_dim=cont_dim,disc_dim=8,
                               boundary_capacity=boundary_cap)
    net_per=backing_bytes_per_environment_v67(num_uavs=n,grid_w=20,q_cap=q_cap,
                                               k_entries=62,pending_window=1)
    radio=net_per*envs
    reserve=int(reserve_gib*1024**3)
    planned=replay['total_bytes']+radio
    return dict(mode='layout_only_not_measured',devices_required_per_seed=1,
                envs=envs,T=T,allocatable_transitions=envs*T,
                sampleable_transitions_when_full=envs*T,
                batch_size=batch,num_agents=n,obs_dim=obs_dim,cont_dim=cont_dim,
                q_cap=q_cap,boundary_cap=boundary_cap,replay=replay,
                radio_soa_bytes=radio,radio_soa_bytes_per_env=net_per,
                known_tensors_bytes=planned,known_tensors_gib=round(planned/1024**3,6),
                unmeasured_context_world_jit_model_activation_reserve_bytes=reserve,
                required_preflight_free_bytes=planned+reserve,
                can_claim_gpu_fit=False,has_cuda_measurement=False,
                warning='Do not claim 5.557GiB is measured; 1M replay not allocated on Sandbox CPU.')


def require_free_vram(budget:dict,device:str,*,safety_fraction:float=.85)->dict:
    """Use this BEFORE allocating Warp World + replay on the selected CUDA GPU."""
    import torch
    if not 0<safety_fraction<=1:raise ValueError('invalid safety fraction')
    if not torch.cuda.is_available():raise RuntimeError('CUDA driver unavailable; cannot preflight VRAM')
    dev=torch.device(device)
    if dev.type!='cuda' or dev.index is None or dev.index>=torch.cuda.device_count():
        raise ValueError('Preflight requires explicit real cuda:<index>')
    free,total=torch.cuda.mem_get_info(dev)
    required=int(budget['required_preflight_free_bytes'])
    safe=int(free*safety_fraction)
    if required>safe:
        raise MemoryError(f'Need {required/1024**3:.3f} GiB incl reserve but safe free VRAM is {safe/1024**3:.3f} GiB on {dev}')
    return dict(device=str(dev),device_total_bytes=int(total),device_free_bytes=int(free),
                safe_free_bytes=safe,required_bytes=required,preflight_passed=True,
                note='Necessary memory condition only, actual runtime allocations not yet profiled')


def main():
    ap=argparse.ArgumentParser()
    for name,default in [('envs',1024),('T',977),('batch',2048),('obs-dim',90),
                         ('cont-dim',4),('q-cap',200),('boundary-cap',32768)]:
        ap.add_argument('--'+name,type=int,default=default)
    ap.add_argument('--reserve-gib',type=float,default=3.0)
    ap.add_argument('--device',default=None,help='If specified, require real GPU and check live free bytes')
    a=ap.parse_args()
    data=estimate_track3_fp32(envs=a.envs,T=a.T,batch=a.batch,
         obs_dim=a.obs_dim,cont_dim=a.cont_dim,q_cap=a.q_cap,
         boundary_cap=a.boundary_cap,reserve_gib=a.reserve_gib)
    if a.device:data['live_preflight']=require_free_vram(data,a.device)
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
