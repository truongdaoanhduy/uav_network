#!/usr/bin/env python3
"""Real V157 Warp observations: FP16/uint16 map quantization and untrained critic Q.
Does NOT claim learned policy/return equivalence; no training or scientific metrics.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def quant_stats(a,b):
    import torch
    d=(a-b).abs()
    return {
        "total":a.numel(),
        "changed":int((a!=b).sum().item()),
        "zeros_lost":int(((a!=0)&(b==0)).sum().item()),
        "ones_created":int(((a<1)&(b==1)).sum().item()),
        "max_abs":float(d.max().item()),
        "mae":float(d.mean().item()),
        "rmse":float(torch.sqrt((d*d).mean()).item()),
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--steps',type=int,default=30)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    import torch,warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3
    from scripts.gpu.v168_overflow_guard import require_no_warp_overflow
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision('highest')
    wp.init()
    torch.manual_seed(44)
    scenario=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
    params=GPUWorldV80Params.from_yaml(scenario,envs=args.envs,device='cuda:0',seed=44)
    stream=wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))
    with wp.ScopedStream(stream):world=WarpParallelMissionV80(params);world.guard()
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    learner=IndependentBMMMATD3(cfg,553,3318,'cuda:0')
    groups={"map":[[],[]],"outside":[[],[]]}
    vals=[]
    true_q=[];half_q=[];fixed_q=[]
    for step in range(args.steps):
        obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                    wp.to_torch(world.buffers['mask']).float()).float()
        assert obs.shape==(args.envs,6,553),obs.shape
        # V157 positional ABI: first 14 telemetry, then 500 map features,
        # then 35 HELLO+four actor flags. NOT 53 telemetry contiguous.
        mapv=obs[...,14:514]
        half=obs.half().float()
        fixed=obs.clone()
        fixed[...,14:514]=(mapv.mul(65535).round().clamp(0,65535).to(torch.uint16).float()/65535)
        for name,select in [('map',slice(14,514)),('outside',slice(None,14))]:
            groups[name][0].append(obs[...,select].reshape(-1).detach().cpu())
            groups[name][1].append(half[...,select].reshape(-1).detach().cpu())
        vals.append(mapv.detach().reshape(-1).cpu())
        with torch.no_grad():
            # Compare SAME original FP32 Q network, untrained actor weights;
            # fixed action and gamma not affected by quantization.
            action=learner.act_batch(obs,deterministic=True,return_tensors=True)
            joint=action.continuous.reshape(args.envs,-1)
            def q(a):
                return learner.critics_q1[0](
                    torch.cat([a.reshape(args.envs,-1),joint],dim=-1)).float()
            true_q.append(q(obs).cpu());half_q.append(q(half).cpu());fixed_q.append(q(fixed).cpu())
        act=action.continuous.contiguous()
        dest=action.destination.to(torch.int32).contiguous()
        with wp.ScopedStream(stream):
            world.step(wp.from_torch(act,dtype=wp.float32),
                       wp.from_torch(dest,dtype=wp.int32))
        require_no_warp_overflow(world,step+1)
        with wp.ScopedStream(stream):world.auto_reset_gpu()
    map_a=torch.cat(groups['map'][0]);map_half=torch.cat(groups['map'][1])
    telem_a=torch.cat(groups['outside'][0]);telem_h=torch.cat(groups['outside'][1])
    fixed_map=(map_a.mul(65535).round().clamp(0,65535).to(torch.uint16).float()/65535)
    q_a=torch.cat(true_q);q_half=torch.cat(half_q);q_fix=torch.cat(fixed_q)
    special=torch.tensor([1.0,1.-1e-5,1.-1e-4,1.-2e-4,1.-4e-4,1.-5e-4,
            1e-2,1e-4,6e-5,1e-5,1e-6,1e-7,1e-8,0.0],dtype=torch.float32)
    out={
        'source':'real frozen V157 Warp encoded obs, no replay insertion, conversion identical to CUDA compact observation storage',
        'quantizer_map_slice':'[14:514] (five pooled 10x10 map channels)',
        'source_world_steps':args.steps,'envs':args.envs,'obs_dim':553,
        'real_map_fp16':quant_stats(map_a,map_half),
        'real_map_uint16_fixed':quant_stats(map_a,fixed_map),
        'real_telemetry_0_14_fp16':quant_stats(telem_a,telem_h),
        'real_map_unique_levels':int(torch.unique(map_a).numel()),
        'real_map_min_nonzero':float(map_a[map_a>0].min().item()) if (map_a>0).any() else None,
        'real_map_clamp_1_fraction':float((map_a==1).float().mean().item()),
        'real_q_abs_error_fp16':quant_stats(q_a,q_half),
        'real_q_abs_error_fixed_map_uint16':quant_stats(q_a,q_fix),
        'critic_is_untrained':True,
        'boundary_f32':special.tolist(),
        'boundary_f16_roundtrip':special.half().float().tolist(),
        'boundary_uint16_fixed':(special.mul(65535).round().clamp(0,65535).to(torch.uint16).float()/65535).tolist(),
        'conclusion':'Quantization and untrained Q sensitivity only; no return/coverage/delivery inference'
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
