#!/usr/bin/env python3
"""Real 1-GPU frozen-scenario Warp -> compact replay -> MATD3/MASAC smoke.

SMOKE ONLY, not a scientific training or canonical V196 11k episode run.
E=8/B=16/R=256 explicitly isolates device/kernel integration on 12GB GPU.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--algorithm',choices=('matd3','masac','both'),default='both')
    parser.add_argument('--steps',type=int,default=5)
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args(argv)
    if not 3<=args.steps<=20:parser.error('Smoke steps must be 3..20')
    import torch
    import warp as wp
    wp.init()
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
    from scripts.gpu.v196_fused_optimizer import enable_fused_adam
    from scripts.gpu.replay_v84 import store_transitions
    from scripts.gpu.v168_overflow_guard import require_no_warp_overflow
    if not torch.cuda.is_available():raise RuntimeError('Real CUDA GPU required')
    if torch.cuda.device_count()!=1:raise RuntimeError('This single-GPU smoke expects exactly one visible GPU')
    torch.manual_seed(44)
    device='cuda:0';E=8;B=16;R=256
    scenario=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
    config=ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml'
    rows=[]
    for algorithm in ('matd3','masac') if args.algorithm=='both' else (args.algorithm,):
        start=time.perf_counter()
        params=GPUWorldV80Params.from_yaml(scenario,envs=E,device=device,seed=44)
        stream=wp.stream_from_torch(torch.cuda.current_stream(torch.device(device)))
        with wp.ScopedStream(stream):
            world=WarpParallelMissionV80(params)
            invariants=world.guard()
        cfg=load_learner_config(config)
        cls=SharedActorBatchedCriticMATD3 if algorithm=='matd3' else SharedActorBatchedCriticMASAC
        learner=cls(cfg,553,3318,device)
        nopts=enable_fused_adam(learner)
        learner.enable_amp_fp16()
        replay=CudaCompactReplay(R,(6,553),3318,device=device,envs=E,final_capacity=64)
        metrics=[]
        for step in range(args.steps):
            obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                                          wp.to_torch(world.buffers['mask']).float())
            assert tuple(obs.shape)==(E,6,553),('bad obs',obs.shape)
            act=learner.act_batch(obs,deterministic=False,return_tensors=True)
            ac=act.continuous.contiguous()
            ad=act.destination.to(dtype=torch.int32).contiguous()
            with wp.ScopedStream(stream):
                world.step(wp.from_torch(ac,dtype=wp.float32),wp.from_torch(ad,dtype=wp.int32))
            nextobs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                                              wp.to_torch(world.buffers['mask']).float())
            rewards=wp.to_torch(world.buffers['reward']).float().clone()
            terminated=wp.to_torch(world.buffers['terminated']).float().clone()
            require_no_warp_overflow(world,step+1)
            stored=store_transitions(replay,obs,obs.reshape(E,-1),act,rewards,nextobs,
                                     nextobs.reshape(E,-1),terminated,world,params,device,'raw',1.0,
                                     return_details=True)
            assert stored['extra_rows']==0
            with wp.ScopedStream(stream):world.auto_reset_gpu()
            if len(replay)>=B:
                out=learner.update(replay.sample(B,target_device=device))
                if not all(math.isfinite(float(v)) for v in out.values()):
                    raise RuntimeError(f'Nonfinite loss for {algorithm}: {out}')
                metrics.append(out)
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated(0)
        rows.append(dict(algorithm=algorithm,device=device,envs=E,batch=B,replay_capacity=R,
                         steps=args.steps,updates=len(metrics),all_losses_finite=True,
                         last_metrics=metrics[-1] if metrics else {},
                         fused_optimizer_count=nopts,peak_torch_allocated_bytes=int(peak),
                         elapsed_s=round(time.perf_counter()-start,3),
                         scenario=str(scenario.relative_to(ROOT)),frozen_scenario=True))
        del learner,replay,world,params
        torch.cuda.empty_cache()
    result=dict(status='PASS',gpu=torch.cuda.get_device_name(0),cuda_count=torch.cuda.device_count(),
                torch_version=torch.__version__,rows=rows,
                caveat='Component integration smoke: not full V196 11k-episode training, not Val100/Test1000')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
