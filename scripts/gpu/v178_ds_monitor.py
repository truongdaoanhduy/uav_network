"""Read-only DS observer: local targets confirmed and DS ignorance before reset.

The probe uses the frozen mission _fuse_uq88_v79 function for each
UAV-receiver and GCS receiver; it never mutates mission, reward or policy.
Truth is used only for scoring, not supplied to an Actor or Critic.
"""
from __future__ import annotations
import math
import numpy as np
from zhang_xue.gpu.state_v67 import HAS_WARP, NetworkBuffersV67, wp
from zhang_xue.gpu.kernels.mission_v79_kernels import _fuse_uq88_v79


def mass_from_counts(p:float,n:float,logmf:float,logme:float)->tuple[float,float,float]:
    """CPU independent numerical oracle for frozen _ds_v79."""
    p=float(p);n=float(n)
    if p<0 or n<0 or not all(math.isfinite(v) for v in (p,n,logmf,logme)):
        raise ValueError("Invalid DS counts")
    if p+n==0: return 0.,0.,1.
    a=p*logmf;b=n*logme
    if abs(logmf-logme)<=1e-7:
        d=(p-n)*logmf
        if p<=n:
            pa=1.;pb=math.exp(-d);pu=math.exp(b)
        else:
            pa=math.exp(d);pb=1.;pu=math.exp(a)
    else:
        shift=max(a,b)
        pa=math.exp(a-shift);pb=math.exp(b-shift);pu=math.exp(min(a,b))
    def minus_expm1(x):
        return -(x+0.5*x*x+x*x*x/6.) if abs(x)<1e-3 else -math.expm1(x)
    mt=pb*minus_expm1(a) if p>0 else 0.
    me=pa*minus_expm1(b) if n>0 else 0.
    norm=max(1e-20,mt+me+pu)
    return mt/norm,me/norm,pu/norm


def inspect_cpu(pos,neg,gen,truth,legal,*,episode_steps,ds_mf,ds_me,
                ds_aoi_eta,static_raw_count,confirm_th,uncertainty_ceiling):
    """Semantic CPU oracle; 7 receivers, 6 origins, legal cells only."""
    pos=np.asarray(pos);neg=np.asarray(neg);gen=np.asarray(gen)
    truth=np.asarray(truth);legal=np.asarray(legal,dtype=np.int32)
    steps=np.asarray(episode_steps)
    if (pos.ndim!=4 or pos.shape!=neg.shape or pos.shape!=gen.shape or
        pos.shape[1:3]!=(7,6) or truth.shape!=(pos.shape[0],pos.shape[3]) or
        legal.ndim!=1 or not legal.size or steps.shape!=(pos.shape[0],) or
        np.unique(legal).size!=legal.size or (legal<0).any() or
        (legal>=pos.shape[3]).any()):
        raise ValueError("Invalid DS ledger oracle dimensions/legal cells")
    if not (0<ds_mf<1 and 0<ds_me<1 and 0<confirm_th<=1 and
            0<=uncertainty_ceiling<=1):
        raise ValueError("Invalid DS monitor thresholds")
    logmf=math.log1p(-ds_mf);logme=math.log1p(-ds_me)
    out=np.zeros((pos.shape[0],3),dtype=np.float64)
    for e in range(pos.shape[0]):
        found=0;team=0.;gcs=0.
        for cid in legal:
            confirmed=False
            for receiver in range(7):
                p=0.;n=0.
                for origin in range(6):
                    tick=int(gen[e,receiver,origin,cid])
                    if tick<0:continue
                    age=max(0,int(steps[e])-tick)
                    weight=1. if static_raw_count else math.exp(-ds_aoi_eta*age)/256.
                    p+=float(pos[e,receiver,origin,cid])*weight
                    n+=float(neg[e,receiver,origin,cid])*weight
                mass=mass_from_counts(p,n,logmf,logme)
                if receiver<6:
                    team+=mass[2]
                    if mass[0]>=confirm_th and mass[2]<=uncertainty_ceiling:
                        confirmed=True
                else:
                    gcs+=mass[2]
            if truth[e,cid] and confirmed:found+=1
        out[e]=[found,team/(len(legal)*6),gcs/len(legal)]
    return out


if HAS_WARP:
    @wp.kernel
    def observe_done_ds_v178(
        net:NetworkBuffersV67,truth:wp.array2d(dtype=wp.uint8),
        done:wp.array(dtype=wp.uint8),ep_step:wp.array(dtype=wp.int32),
        legal:wp.array(dtype=wp.int32),num_legal:int,
        legal_mask:wp.array2d(dtype=wp.uint8),random_geometry:int,
        out:wp.array2d(dtype=wp.float32),
        logmf:wp.float64,logme:wp.float64,eta:float,static_raw_count:int,
        confirm:float,ceiling:float,
    ):
        e=wp.tid()
        if done[e]==wp.uint8(0):
            return
        t=int(ep_step[e])
        found=int(0)
        uav_ignorance=float(0.)
        gcs_ignorance=float(0.)
        n_actual_legal=int(0)
        for j in range(num_legal):
            cid=int(legal[j])
            if random_geometry != 0 and legal_mask[e,cid] == wp.uint8(0):
                continue
            n_actual_legal += 1
            confirmed_any=int(0)
            for u in range(6):
                m=_fuse_uq88_v79(net,e,u,cid,t,logmf,logme,eta,static_raw_count)
                uav_ignorance+=m[2]
                if m[0]>=confirm and m[2]<=ceiling:
                    confirmed_any=1
            if truth[e,cid]!=wp.uint8(0) and confirmed_any!=0:
                found+=1
            m_gcs=_fuse_uq88_v79(net,e,6,cid,t,logmf,logme,eta,static_raw_count)
            gcs_ignorance+=m_gcs[2]
        out[e,0]=float(found)
        out[e,1]=uav_ignorance/(float(wp.max(1,n_actual_legal))*6.)
        out[e,2]=gcs_ignorance/float(wp.max(1,n_actual_legal))


def observe_done_world(world)->np.ndarray:
    """After step, before reset, only if at least one world is done."""
    import torch
    if not HAS_WARP:
        raise RuntimeError("NVIDIA Warp required for local DS monitor")
    if not hasattr(world,"_v178_monitor_out"):
        world._v178_monitor_out=wp.zeros(
            (int(world.envs),3),dtype=wp.float32,device=world.device)
    n_legal=int(world.legal.shape[0])
    if n_legal<1 or n_legal>400:
        raise ValueError("Invalid V157 legal cell count")
    p=world.params
    args=[
        world.network.state,world.buffers["truth"],world.buffers["done"],
        world.buffers["episode_step"],world.legal,n_legal,
        world.buffers["target_legal_mask"],int(p.random_geometry),
        world._v178_monitor_out,float(world.logmf),float(world.logme),
        float(p.ds_aoi_eta),int(p.static_raw_count),
        float(p.confirm_th),float(p.ds_uncertainty_ceiling),
    ]
    if str(world.device).startswith("cuda"):
        stream=wp.stream_from_torch(torch.cuda.current_stream(torch.device(world.device)))
        with wp.ScopedStream(stream):
            wp.launch(observe_done_ds_v178,dim=int(world.envs),inputs=args,device=world.device)
    else:
        wp.launch(observe_done_ds_v178,dim=int(world.envs),inputs=args,device=world.device)
    result=wp.to_torch(world._v178_monitor_out).cpu().numpy()
    done=wp.to_torch(world.buffers["done"]).cpu().numpy().astype(bool)
    active=result[done]
    if (active.ndim!=2 or active.shape[1]!=3 or not np.isfinite(active).all()
        or (active[:,0]<0).any() or (active[:,0]>p.num_targets).any()
        or not np.allclose(active[:,0],np.rint(active[:,0]),atol=1e-5)
        or (active[:,1:] < -1e-5).any() or (active[:,1:]>1+1e-5).any()):
        raise ValueError("Invalid GPU local target/DS observer output")
    return result
