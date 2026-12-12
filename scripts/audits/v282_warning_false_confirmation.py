#!/usr/bin/env python3
"""V282 diagnostic: provenance of safety bit-8 warnings and GCS false positives.

Read-only: no change to simulator kernel physics, sensor, reward or thresholds.
Inspect pre-step positions + post-shield velocities and GCS evidence counts.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SCENARIO=ROOT/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/gpu'),str(ROOT/'research/zhang_xue/src')]

import warp as wp
from zhang_xue.gpu.state_v67 import HAS_WARP
from zhang_xue.gpu.kernels.mission_v79_kernels import _safe_xy_v79,_pair_safe_v79

if HAS_WARP:
    @wp.kernel
    def _warning_classify_v282(
        previous_pos:wp.array3d(dtype=wp.float32),
        v_safe:wp.array3d(dtype=wp.float32),
        battery:wp.array2d(dtype=wp.float32),
        buildings:wp.array2d(dtype=wp.float32),
        n_building:int,b_stride:int,
        margin_a_max:float,margin_safe_d:float,
        out:wp.array2d(dtype=wp.int32),
    ):
        e=wp.tid()
        n_bnd=int(0)
        n_build=int(0)
        n_pair=int(0)
        for u in range(6):
            if battery[e,u]<=0.0:
                continue
            x=previous_pos[e,u,0];y=previous_pos[e,u,1]
            vx=v_safe[e,u,0];vy=v_safe[e,u,1]
            if _safe_xy_v79(x,y,vx,vy,buildings,n_building,margin_a_max,e*b_stride)==0:
                nx=x+vx; ny=y+vy
                v_norm=wp.sqrt(vx*vx+vy*vy)
                inv2a=0.5/wp.max(1.0e-6,margin_a_max)
                if (nx-wp.max(0.0,-vx)*v_norm*inv2a<10.0 or
                    nx+wp.max(0.0,vx)*v_norm*inv2a>990.0 or
                    ny-wp.max(0.0,-vy)*v_norm*inv2a<10.0 or
                    ny+wp.max(0.0,vy)*v_norm*inv2a>990.0):
                    n_bnd +=1
                else:
                    n_build +=1
        for i in range(6):
            for j in range(i+1,6):
                if battery[e,i]<=0.0 and battery[e,j]<=0.0:continue
                vix=0.0 if battery[e,i]<=0.0 else v_safe[e,i,0]
                viy=0.0 if battery[e,i]<=0.0 else v_safe[e,i,1]
                vjx=0.0 if battery[e,j]<=0.0 else v_safe[e,j,0]
                vjy=0.0 if battery[e,j]<=0.0 else v_safe[e,j,1]
                if _pair_safe_v79(
                    previous_pos[e,i,0],previous_pos[e,i,1],vix,viy,
                    previous_pos[e,j,0],previous_pos[e,j,1],vjx,vjy,
                    margin_safe_d,margin_a_max)==0:
                    n_pair+=1
        out[e,0]=n_bnd
        out[e,1]=n_build
        out[e,2]=n_pair


def classify_warning_sources(world,previous_positions):
    """(E,3) [boundary braking, building braking, inter-UAV braking] integer."""
    import torch
    if not HAS_WARP:raise RuntimeError("Warp is required")
    if not isinstance(previous_positions,torch.Tensor) or previous_positions.shape!=(world.envs,7,3):
        raise ValueError("Pre-step positions must have shape (E,7,3)")
    if not previous_positions.is_contiguous():
        previous_positions=previous_positions.contiguous()
    scratch=getattr(world,'_v282_warning_source_buf',None)
    if scratch is None:
        scratch=wp.zeros((world.envs,3),dtype=wp.int32,device=world.device)
        world._v282_warning_source_buf=scratch
    world._launch(_warning_classify_v282,world.envs,[
        wp.from_torch(previous_positions),world.buffers["v_safe"],
        world.buffers["battery"],world.build_wp,
        len(world.buildings),int(world.b_stride),
        float(world.params.a_max_mps2),float(world.params.uav_safe_distance_m),
        scratch])
    return wp.to_torch(scratch)


def run_audit(args):
    import random
    import numpy as np
    import torch
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts
    from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3
    from uav_network.algorithms.configuration.loader import load_learner_config
    from p02_run_state import uniform_warmup_action

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    wp.init()
    p=GPUWorldV80Params.from_yaml(
        SCENARIO,envs=args.envs,device=args.device,seed=args.seed,
        emit_pooled_observation=False)
    wp_stream=wp.stream_from_torch(torch.cuda.current_stream(args.device)) if args.device.startswith('cuda') else None
    ctx=wp.ScopedStream(wp_stream) if wp_stream is not None else __import__('contextlib').nullcontext()
    with ctx:
        world=WarpParallelMissionV80(p)
        cfg=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
        # Same canonical actor weight-init torch RNG consumption before random warmup.
        _unused_model=CanonicalContinuousMATD3(cfg,55,330,device=args.device)
        del _unused_model
        events=[]
        warning_env_steps=0
        warning_types=[0,0,0]
        false_new=0
        overflow_count=0
        for t in range(args.steps):
            obs=wp.to_torch(world.buffers["obs"])
            mask=wp.to_torch(world.buffers["mask"]).float()
            local=local_ds_from_world_v280(world,learner_device=args.device)
            encoded=encode_actor_observation_v277(obs,mask,'zhang_local55',local_ds=local)
            action=uniform_warmup_action(encoded)
            before=wp.to_torch(world.buffers["positions"]).clone()
            old_fp_ever=wp.to_torch(world.buffers["gcs_fp_ever"]).clone()
            world.step(wp.from_torch(action.continuous),wp.from_torch(action.destination.int()))
            reasons=wp.to_torch(world.buffers["safety_reason"])
            warning=((reasons & 8)!=0)
            counts=classify_warning_sources(world,before)
            warning_env_steps += int(warning.sum().item())
            warning_types=[z+int(v) for z,v in zip(warning_types,counts[warning].sum(0).cpu().tolist())]
            if bool(warning.any()) and len([x for x in events if x['type']=='braking'])<args.max_examples:
                for e in torch.nonzero(warning,as_tuple=False).flatten().cpu().tolist():
                    events.append(dict(type='braking',world=e,vector_step=t+1,
                        flag=int(reasons[e].item()),sources=counts[e].cpu().tolist(),
                        old_xy=before[e,:6,:2].cpu().tolist(),
                        v_safe=wp.to_torch(world.buffers["v_safe"])[e].cpu().tolist(),
                        max_speed=float(wp.to_torch(world.buffers["v_safe"])[e].norm(dim=-1).max().item())))
                    if len([x for x in events if x['type']=='braking'])>=args.max_examples:break
            fp = wp.to_torch(world.buffers["gcs_fp_ever"])
            rising=(fp>old_fp_ever)
            if bool(rising.any()):
                for e,cid in torch.nonzero(rising,as_tuple=False).cpu().tolist():
                    false_new+=1
                    counts_p=wp.to_torch(world.network.state.ledger_pos)[e,6,:,cid].cpu().numpy()
                    counts_n=wp.to_torch(world.network.state.ledger_neg)[e,6,:,cid].cpu().numpy()
                    generations=wp.to_torch(world.network.state.ledger_gen)[e,6,:,cid].cpu().numpy()
                    ds=fuse_raw_provenance_counts(counts_p,counts_n,generations,mf=p.ds_mf,me=p.ds_me,mode='sum')
                    events.append(dict(type='false_gcs_confirmation',world=e,vector_step=t+1,
                        native_cell=int(cid),ground_truth_target=bool(wp.to_torch(world.buffers["truth"])[e,cid].item()),
                        positive_by_origin=counts_p.tolist(),negative_by_origin=counts_n.tolist(),
                        generation_by_origin=generations.tolist(),
                        fused_F=float(ds[0]),fused_U=float(ds[2])))
            overflow_count+=int(wp.to_torch(world.network.data["overflow"]).sum().item())
            world.auto_reset_gpu()
        return {
            'seed':args.seed,'envs':args.envs,'steps':args.steps,
            'warning_env_steps':warning_env_steps,
            'warning_sources_count':dict(zip(('boundary_braking','building_braking','pair_braking'),warning_types)),
            'false_confirmation_events':false_new,'network_overflow_events':overflow_count,
            'examples':events,
        }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--steps',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=44)
    parser.add_argument('--max-examples',type=int,default=8)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run_audit(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print('V282_WARNING_FP_DIAG',json.dumps({
        k:v for k,v in result.items() if k!='examples'}),flush=True)
    print('V282_FP_EXAMPLES',json.dumps([x for x in result['examples'] if x['type']=='false_gcs_confirmation']),flush=True)


if __name__=='__main__':main()
