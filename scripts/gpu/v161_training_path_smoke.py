#!/usr/bin/env python3
"""V161 GPU-only reproduction: real V157 XY2 world+masked MATD3 actor-delay2+MASAC+held-out.

This is a small integration smoke, NOT 20k episodes of training and NOT proof of convergence.
No W&B/HF network, random exploratory samples, or source/YAML mutations.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src"),str(ROOT/"scripts/gpu")]
SCENARIO=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
LEARNER=ROOT/"configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--envs",type=int,default=8)
    parser.add_argument("--eval-episodes",type=int,default=8)
    parser.add_argument("--seed",type=int,default=44)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    if args.device.startswith("cuda") is False:
        parser.error("V161 smoke intentionally runs CUDA, so CPU-only passes cannot mislead")
    if not 1<=args.envs<=64 or not 0<=args.eval_episodes<=32:
        parser.error("Scope-limited small GPU integration smoke")
    import torch
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.v147_masked_continuous import CanonicalContinuousMATD3
    from uav_network.algorithms.baselines.v149_masked_continuous import CanonicalContinuousMASAC
    from episode_metrics_v87 import evaluate_policy_heldout

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA unavailable")
    torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(args.seed)
    wp.init()
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(SCENARIO)!="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530":
        raise RuntimeError("V157 scenario drift")
    rows={}
    for name,cls in (("matd3",CanonicalContinuousMATD3),
                     ("masac",CanonicalContinuousMASAC)):
        started=time.monotonic()
        cfg=load_learner_config(LEARNER)
        p=GPUWorldV80Params.from_yaml(SCENARIO,envs=args.envs,device=args.device,
                                      seed=args.seed)
        world=WarpParallelMissionV80(p)
        model=cls(cfg,observation_dim=553,state_dim=3318,device=args.device)
        def read_obs():
            raw=wp.to_torch(world.buffers["obs"]).float()
            mask=wp.to_torch(world.buffers["mask"]).float()
            return encode_actor_input_torch(raw,mask).contiguous()
        before_actor=[t.detach().clone() for t in model.actors[0].parameters()]
        before_tgt=[t.detach().clone() for t in model.target_actors[0].parameters()] if name=="matd3" else None
        before_tgtcrit=[t.detach().clone() for t in model.target_q1[0].parameters()]
        train_metrics=[]
        for vstep in (1,2):
            old=read_obs()
            assert old.shape==(args.envs,6,553)
            act=model.act_batch(old,deterministic=False,return_tensors=True)
            assert act.continuous.shape==(args.envs,6,2)
            assert act.destination.shape==(args.envs,6)
            motion=act.continuous.contiguous()
            dest=act.destination.to(device=args.device,dtype=torch.int32).contiguous()
            stream=wp.stream_from_torch(torch.cuda.current_stream(motion.device))
            with wp.ScopedStream(stream):
                world.step(wp.from_torch(motion,dtype=wp.float32),
                           wp.from_torch(dest,dtype=wp.int32))
            nextobs=read_obs()
            reward=wp.to_torch(world.buffers["reward"]).float().clone()
            terminal=wp.to_torch(world.buffers["terminated"]).float().clone()
            assert torch.isfinite(reward).all()
            sample=dict(observation=old.detach(),next_observation=nextobs.detach(),
                        state=old.reshape(args.envs,-1).detach(),
                        next_state=nextobs.reshape(args.envs,-1).detach(),
                        continuous=motion.detach(),reward=reward.detach(),terminated=terminal.detach())
            stats={k:float(x) for k,x in model.update(sample).items()}
            assert all(math.isfinite(x) for x in stats.values()),stats
            train_metrics.append(stats)
            if name=="matd3" and vstep==1:
                assert "actor_loss" not in stats,stats
                assert all(torch.equal(before,after) for before,after in
                    zip(before_actor,model.actors[0].parameters()))
            with wp.ScopedStream(stream):
                world.auto_reset_gpu()
        assert model.updates==2
        assert "actor_loss" in train_metrics[-1],(name,train_metrics[-1])
        actor_after=list(model.actors[0].parameters())
        actor_diff=math.sqrt(sum(float(torch.sum((a.detach()-b)**2).item())
                                 for a,b in zip(actor_after,before_actor)))
        assert actor_diff>0.0,(name,actor_diff)
        tar_diff=math.sqrt(sum(float(torch.sum((a.detach()-b)**2).item())
                                 for a,b in zip(model.target_q1[0].parameters(),before_tgtcrit)))
        assert tar_diff>0.0,(name,tar_diff)
        item=dict(status="PASS",actual_cuda_warp_world_steps=2,critic_updates=2,
                  actor_loss_step1=train_metrics[0].get("actor_loss"),
                  actor_loss_step2=train_metrics[1].get("actor_loss"),
                  final_metrics=train_metrics[-1],actor_l2_parameter_change=actor_diff,
                  target_critic_l2_parameter_change=tar_diff)
        if name=="matd3":
            assert before_tgt is not None
            err=max(float((target.detach()-(old*(1.-model.tau)+
                        actor.detach()*model.tau)).abs().max().item())
                    for old,actor,target in zip(before_tgt,model.actors[0].parameters(),
                                                 model.target_actors[0].parameters()))
            assert err<=1e-6,err
            assert "actor_loss" not in train_metrics[0]
            item["actor_polyak_max_abs_error"]=err
            item["policy_delay"]=int(model.policy_delay)
        if args.eval_episodes:
            # V161 patched evaluator: deterministic 1000-step held-out on non-default
            # PyTorch stream to ensure Warp+Torch zero-copy sharing is ordered.
            torch_stream=torch.cuda.Stream(device=args.device)
            with torch.cuda.stream(torch_stream):
                eval_out=evaluate_policy_heldout(
                    model,SCENARIO,(),episodes=args.eval_episodes,
                    eval_seed=args.seed+100000 if name=="matd3" else args.seed+200000,
                    horizon=1000,world_device=args.device,learner_device=args.device)
            torch.cuda.current_stream().wait_stream(torch_stream)
            assert eval_out["completed_episodes"]==args.eval_episodes,(
                name,eval_out["completed_episodes"])
            assert len(eval_out["episode_records"]["return"])==args.eval_episodes
            assert all(math.isfinite(x) for x in eval_out["episode_records"]["return"])
            for label in ("team_coverage_legal_pct","gcs_delivered_coverage_legal_pct"):
                assert eval_out["metrics"][label]["count"]==args.eval_episodes
            item["heldout_eval"]=dict(status="PASS",completed_episodes=eval_out["completed_episodes"],
                                       mean_return=eval_out["metrics"]["return"]["mean"],
                                       deterministic=eval_out["deterministic"],
                                       stream="non_default_torch_cuda_stream",
                                       horizon=1000)
        torch.cuda.synchronize()
        item["elapsed_seconds"]=round(time.monotonic()-started,3)
        rows[name]=item
    out=dict(status="PASS",scenario_sha256=sha(SCENARIO),
             canonical_sha256=sha(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py"),
             source_commit=__import__("subprocess").check_output(
                 ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             envs=args.envs,episodes_per_heldout=args.eval_episodes,
             note="two optimizer updates and held-out only, not a convergence or statistical test",
             algorithms=rows,
             torch_cuda_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/1024**2,3))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
