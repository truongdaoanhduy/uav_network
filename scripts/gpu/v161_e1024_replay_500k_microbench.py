#!/usr/bin/env python3
"""V161 exact-dimension E1024/R500K/B2048 GPU MARL training path microbenchmark.

Three Warp vector-steps + two gradient updates/algorithm, fully-shape checked,
without changing locked V157 YAML or canonical learner. Do NOT extrapolate
from two steps to a 20k-episode training time or replay-full-memory proof.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src"),str(ROOT/"scripts/gpu")]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=44)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--algorithms",choices=("both","matd3","masac"),default="both")
    args=p.parse_args()
    import torch
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.v147_masked_continuous import CanonicalContinuousMATD3
    from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC
    from v141_cpu_only_replay import CPUOnlyReplay
    from v140_training_recipe import replay_preflight
    from v161_optimizer_forensics import gradient_metrics
    from run_v151_episode_rollout import require_no_warp_overflow
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(args.seed)
    wp.init()
    scenario=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
    if hashlib.sha256(scenario.read_bytes()).hexdigest()!="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530":
        raise RuntimeError("frozen V157 SHA mismatch")
    before=replay_preflight(capacity=500000,obs_dim=553,device="cpu",compact=True)
    if before["required_gib"]<12 or before["required_gib"]>13:
        raise RuntimeError("Unexpected replay FP32 allocation dimensions")
    output={"status":"RUNNING","source_git_commit":__import__("subprocess").check_output(
            ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "seed":args.seed,"envs":1024,"replay_capacity":500000,"minibatch_size":2048,
            "steps_per_algorithm":3,"updates_per_algorithm":2,
            "cpu_only_replay_preflight":before,"algorithm_results":{},
            "scientific_limit":"warm replay not full; wall-time includes first kernel jit and optimizer init"}
    for name,cls in (("matd3",CanonicalContinuousMATD3),("masac",CanonicalContinuousMASAC)):
        if args.algorithms!="both" and name!=args.algorithms:
            continue
        started=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        cfg=load_learner_config(ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml")
        par=GPUWorldV80Params.from_yaml(scenario,envs=1024,device=args.device,seed=args.seed)
        world=WarpParallelMissionV80(par)
        model=cls(cfg,553,6*553,device=args.device)
        replay=CPUOnlyReplay(500000,(6,553),3318,seed=args.seed,device="cpu",continuous_dim=2)
        assert replay.storage_location=="cpu"
        assert all(v.device.type=="cpu" for v in replay.data.values())
        assert replay.allocated_bytes > 12*1024**3
        def obs():
            raw=wp.to_torch(world.buffers["obs"]).float()
            mask=wp.to_torch(world.buffers["mask"]).float()
            return encode_actor_input_torch(raw,mask).contiguous()
        times=[]
        for it in (1,2,3):
            old=obs()
            act=model.act_batch(old,deterministic=False,return_tensors=True)
            motion=act.continuous.contiguous()
            route=act.destination.to(device=args.device,dtype=torch.int32).contiguous()
            t0=time.monotonic()
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(motion.device))):
                world.step(wp.from_torch(motion,dtype=wp.float32),
                           wp.from_torch(route,dtype=wp.int32))
            require_no_warp_overflow(world,it)
            newest=obs()
            rew=wp.to_torch(world.buffers["reward"]).float().clone()
            term=wp.to_torch(world.buffers["terminated"]).float().clone()
            assert torch.isfinite(rew).all()
            replay.add_batch(old,old.reshape(1024,-1),act,rew,
                             newest,newest.reshape(1024,-1),term)
            torch.cuda.synchronize()
            collect_sec=time.monotonic()-t0
            assert len(replay)==it*1024
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(motion.device))):
                world.auto_reset_gpu()
            if len(replay)>=2048:
                t1=time.monotonic()
                batch=replay.sample(2048,target_device=args.device)
                assert batch["state"].shape==(2048,3318)
                assert batch["continuous"].shape==(2048,6,2)
                assert all(t.is_cuda for t in batch.values())
                stats={k:float(v) for k,v in model.update(batch).items()}
                stats.update(gradient_metrics(model,actor_updated=("actor_loss" in stats)))
                assert all(math.isfinite(v) for v in stats.values()),stats
                torch.cuda.synchronize()
                times.append(dict(step=it,collection_wall_sec=collect_sec,
                                  minibatch_update_wall_sec=round(time.monotonic()-t1,4),
                                  stats=stats))
            else:
                times.append(dict(step=it,collection_wall_sec=collect_sec))
        assert model.updates==2
        output["algorithm_results"][name]=dict(status="PASS",actual_optimizer_updates=model.updates,
             replay_storage="CPU FP32",replay_allocated_gib=round(replay.allocated_bytes/1024**3,3),
             replay_populated_transitions=len(replay),elapsed_seconds=round(time.monotonic()-started,3),
             torch_cuda_peak_mib=round(torch.cuda.max_memory_allocated()/1024**2,3),
             steps=times)
        del replay,world,model,par,cfg
        gc.collect()
        torch.cuda.empty_cache()
    output["status"]="PASS"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
