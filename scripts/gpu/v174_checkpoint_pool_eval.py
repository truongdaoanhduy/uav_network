"""V174 fixed-size Warp checkpoint cohort evaluator (diagnostics, not model selection).

Example: 4096 Warp environments; checkpoint #1 env 1..100, checkpoint #2
env 101..200, ..., checkpoint #41 env 4001..4096. If there are fewer
checkpoints, unused environments stay unscored. Each checkpoint sees a
DIFFERENT set of world lanes. This UNPAIRED diagnostic must NOT rank models.
Final held-out testing uses the independently selected best checkpoint on a
common fixed-seed set of up to 4096 envs in the original evaluator.
"""
from __future__ import annotations
import argparse
import glob
import hashlib
import json
import math
import os
import threading
import time
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from scripts.gpu.v174_checkpoint_pool import plan_waves,plan_as_json

SCENARIO=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
EXPECTED_SCENARIO_SHA="8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530"
EXPECTED_LEARNER_SHA="b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135"


def _sha_file(path):
    hash=hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda:fp.read(1<<20),b""):
            hash.update(block)
    return hash.hexdigest()


class ActorOnlyCheckpoint:
    """Same 6 plain PyTorch actors as canonical; no critics/optimizer on GPU."""

    def __init__(self,*,actors,algorithm,obs_dim,state_dim,model_updates,
                 checkpoint_path):
        self.actors=actors
        self.algorithm=algorithm
        self.obs_dim=int(obs_dim)
        self.state_dim=int(state_dim)
        self.num_uavs=6
        self.model_updates=int(model_updates)
        self.checkpoint_path=str(checkpoint_path)

    @classmethod
    def load(cls,path,algorithm,device):
        import torch
        from torch import nn
        from uav_network.algorithms.baselines.canonical_continuous import _plain_relu_mlp
        path=Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if algorithm not in ("matd3","masac"):
            raise ValueError("Unsupported canonical algorithm")
        data=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
        expected="v87_canonical_continuous_"+algorithm
        shared_format="v192_shared_actor_"+algorithm
        bn_shared='v207_bn_shared_actor_'+algorithm
        bn_independent='v207_bn_independent_actor_'+algorithm
        is_bn=data.get('format') in (bn_shared,bn_independent)
        is_shared=data.get('format') in (shared_format,bn_shared)
        if data.get('format') not in (expected,shared_format,bn_shared,bn_independent):
            raise ValueError("Checkpoint format/algorithm mismatch: "+str(data.get("format")))
        if is_bn != (data.get('actor_architecture')=='linear_bn_relu_actor_only'):
            raise ValueError('BN checkpoint architecture tag mismatch')
        if not is_shared and data.get("sharing","independent_6")!="independent_6":
            raise ValueError("Legacy checkpoint cannot declare shared actor parameters")
        obs_dim=int(data["obs_dim"])
        state_dim=int(data["state_dim"])
        conf=data["config"]
        if int(conf["continuous_dim"])!=2 or int(conf["world"]["num_uavs"])!=6:
            raise ValueError("Noncanonical action/UAV contract")
        if obs_dim!=553 or state_dim!=3318:
            raise ValueError("V157 local/global observation schema mismatch")
        hp=conf[algorithm]
        if hp["activation"]!="relu" or hp["actor_layer_norm"] or hp["critic_layer_norm"]:
            raise ValueError("Noncanonical checkpoint architecture")
        hidden=hp["hidden_sizes"]
        if is_bn:
            from scripts.gpu.v207_actor_batchnorm import bn_actor_mlp
            constructor=bn_actor_mlp
        else:
            constructor=_plain_relu_mlp
        if is_shared:
            if data.get("sharing")!="actor_all_6":raise ValueError("Shared actor metadata missing")
            shared=constructor(obs_dim,hidden,2 if algorithm=="matd3" else 4)
            actors=nn.ModuleList([shared]*6)
        else:
            actors=nn.ModuleList([constructor(obs_dim,hidden,2 if algorithm=="matd3" else 4) for _ in range(6)])
        (actors[0] if is_shared else actors).load_state_dict(data["actors"],strict=True)
        actors=actors.to(device).eval().requires_grad_(False)
        return cls(actors=actors,algorithm=algorithm,obs_dim=obs_dim,
                   state_dim=state_dim,model_updates=data.get("updates",0),
                   checkpoint_path=path)


def policy_actions(model,obs):
    import torch
    if tuple(obs.shape[1:])!=(6,model.obs_dim):
        raise ValueError("Wrong encoded observations")
    with torch.no_grad():
        alive=(obs[...,9:10]>0.5).to(dtype=obs.dtype)
        motion=[]
        for u in range(6):
            x=model.actors[u](obs[:,u])
            if model.algorithm=="masac":
                x=x[...,:2]  # deterministic SAC: tanh(mean), no sampling
            motion.append(torch.tanh(x))
        return (torch.stack(motion,dim=1)*alive).contiguous()


def build_assignment_mask(groups,*,capacity):
    import torch
    mask=torch.zeros(capacity,dtype=torch.bool)
    for g in groups:
        if not (0<=g.start<g.end<=capacity) or mask[g.start:g.end].any():
            raise ValueError("Overlapping / out of bounds checkpoint group")
        mask[g.start:g.end]=True
    return mask


def _parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algorithm",choices=("masac","matd3"),required=True)
    p.add_argument("--checkpoint-glob",default=None)
    p.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    p.add_argument("--capacity",type=int,default=4096)
    p.add_argument("--group-size",type=int,default=100)
    p.add_argument("--split",choices=("validation","test"),default="validation")
    p.add_argument("--eval-seed",type=int,default=None)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--smoke-steps",type=int,default=0,
                   help="Run incomplete short integration, explicitly NOT an eval")
    p.add_argument("--allow-incomplete-smoke",action="store_true")
    p.add_argument("--resource-poll-sec",type=float,default=2.0)
    a=p.parse_args()
    paths=list(a.checkpoints)
    if a.checkpoint_glob:
        paths.extend(Path(p) for p in sorted(glob.glob(a.checkpoint_glob)))
    if not paths:
        p.error("Pass --checkpoints or --checkpoint-glob")
    if a.capacity!=4096 and (a.capacity<1 or a.capacity>4096):
        p.error("Capacity must be 1..4096")
    if not 1<=a.group_size<=a.capacity:
        p.error("Invalid group size")
    if a.smoke_steps and not a.allow_incomplete_smoke:
        p.error("Smoke steps require --allow-incomplete-smoke; never mislabel incomplete eval")
    if a.smoke_steps<0 or a.smoke_steps>1000:
        p.error("Smoke steps must be 0..1000")
    if not math.isfinite(a.resource_poll_sec) or not 0.2<=a.resource_poll_sec<=60:
        p.error("Resource sample period must be 0.2..60 seconds")
    a.checkpoint_paths=paths
    a.eval_seed=(144044 if a.split=="validation" else 244044) if a.eval_seed is None else a.eval_seed
    if not 0<=a.eval_seed<=2**31-1-(len(paths)//40+1)*10000:
        p.error("Invalid held-out seed")
    if a.output.exists():
        p.error("Refuse overwrite of evaluation results")
    return a


def evaluate_wave(args,groups,world_seed):
    import numpy as np
    import torch
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
    from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker,summarize_series

    dev=torch.device(args.device)
    if dev.type!="cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU checkpoint pool requires CUDA")
    if dev.index is None or dev.index>=torch.cuda.device_count():
        raise RuntimeError("Requested checkpoint-pool CUDA device does not exist")
    torch.cuda.set_device(dev)  # Set device BEFORE initializing Warp or its stream.
    wp.init()
    stream=wp.stream_from_torch(torch.cuda.current_stream(dev))
    with wp.ScopedStream(stream):
        params=GPUWorldV80Params.from_yaml(SCENARIO,envs=args.capacity,
                                           device=args.device,seed=world_seed)
        world=WarpParallelMissionV80(params)
    models=[ActorOnlyCheckpoint.load(g.checkpoint,args.algorithm,dev) for g in groups]
    assert all(m.obs_dim==553 and m.num_uavs==6 for m in models)
    assigned=build_assignment_mask(groups,capacity=args.capacity).numpy()
    finished=~assigned.copy()
    tracker=CompletedEpisodeTracker(args.capacity,e_max_j=float(params.e_max_j),num_targets=15)
    labels=np.full(args.capacity,-1,dtype=np.int32)
    for j,g in enumerate(groups):
        labels[g.start:g.end]=j
    score_lists=[{key:[] for key in tracker.records} for _ in groups]
    # Preserve the exact world-slot provenance of each completed episode;
    # score_lists append in the same per-step sorted done_ids order.
    slot_lists=[[] for _ in groups]
    finish_steps=[[] for _ in groups]
    finish_reasons=[[] for _ in groups]
    t0=time.monotonic()
    actual_steps=0
    limit=args.smoke_steps or 1000
    for step in range(limit):
        if finished.all():
            break
        obs=encode_actor_input_torch(
            wp.to_torch(world.buffers["obs"]).to(dev),
            wp.to_torch(world.buffers["mask"]).to(dev,dtype=torch.float32))
        full_action=torch.zeros((args.capacity,6,2),dtype=torch.float32,device=dev)
        destinations=event_driven_comm_action_torch(obs).to(dtype=torch.int32)
        for j,g in enumerate(groups):
            if np.all(finished[g.start:g.end]):
                continue
            full_action[g.start:g.end]=policy_actions(models[j],obs[g.start:g.end])
        active=torch.as_tensor(~finished,device=dev)
        full_action*=active[:,None,None]
        destinations*=active[:,None].to(dtype=destinations.dtype)
        with wp.ScopedStream(stream):
            world.step(wp.from_torch(full_action.contiguous(),dtype=wp.float32),
                       wp.from_torch(destinations.contiguous(),dtype=wp.int32))
        overflow=wp.to_torch(world.network.data["overflow"])
        bad=int((overflow*active.to(dtype=overflow.dtype)).sum().item())
        if bad:
            raise RuntimeError("GPU network overflow in checkpoint pool at step "+
                               str(step+1)+" worlds="+str(bad))
        reward=wp.to_torch(world.buffers["reward"]).to(dev,dtype=torch.float32)
        done=wp.to_torch(world.buffers["done"]).to(dev,dtype=torch.float32)
        reason=wp.to_torch(world.buffers["termination_reason"]).to(dev)
        masks=active.float()
        new_done=(done.cpu().numpy()>0.5)&(~finished)
        done_ids=np.nonzero(new_done)[0]
        old_count=len(tracker.records["return"])
        tracker.record_step_world(world,reward*masks,done*masks,reason)
        recorded=len(tracker.records["return"])-old_count
        if recorded!=len(done_ids):
            raise RuntimeError("Checkpoint per-world result attribution mismatch")
        reasons=tracker.last_completed_termination_masks
        if (len(reasons)!=recorded or tracker.last_completed_env_ids!=[int(v) for v in done_ids]):
            raise RuntimeError("Completed episode slot/reason ordering mismatch")
        for index,reason in zip(done_ids,reasons):
            j=int(labels[index])
            if j<0:raise RuntimeError("Unassigned world completed in GPU pool")
            slot_lists[j].append(int(index)+1)
            finish_steps[j].append(step+1)
            finish_reasons[j].append(int(reason))
        for k,key in enumerate(tracker.records):
            newvals=tracker.records[key][old_count:old_count+recorded]
            if len(newvals)==recorded:
                for index,value in zip(done_ids,newvals):
                    j=int(labels[index])
                    if j<0:
                        raise RuntimeError("Unassigned checkpoint env completed")
                    score_lists[j][key].append(float(value))
        finished[done_ids]=True
        actual_steps=step+1
    output=[]
    for j,g in enumerate(groups):
        scores=score_lists[j]
        completed=len(scores["return"])
        if (completed>g.count or len(slot_lists[j])!=completed
            or len(finish_steps[j])!=completed or len(finish_reasons[j])!=completed
            or len(set(slot_lists[j]))!=completed):
            raise RuntimeError("Invalid per-env episode provenance cardinality")
        output.append(dict(checkpoint=str(g.checkpoint),checkpoint_sha256=_sha_file(g.checkpoint),
            checkpoint_index=g.rank+1,group_size_requested=args.group_size,
            env_slot_first=g.start+1,env_slot_last=g.end,
            completed_episodes=completed,expected_episodes=g.count,
            model_updates=models[j].model_updates,
            metric_summary={k:summarize_series(v) for k,v in scores.items()},
            episode_env_slot_1based=slot_lists[j],
            episode_completion_vector_step=finish_steps[j],
            episode_termination_reason_mask=finish_reasons[j],
            episode_records=scores))
    all_complete=bool(finished.all())
    return dict(status="COMPLETE" if all_complete else "INCOMPLETE_SMOKE",
        comparison_paired=False,valid_for_checkpoint_selection=False,
        completed_episodes=sum(v["completed_episodes"] for v in output),
        expected_episodes=sum(g.count for g in groups),
        allocated_worlds=args.capacity,active_worlds=int(assigned.sum()),
        unused_worlds=int(args.capacity-int(assigned.sum())),
        eval_seed=world_seed,steps_executed=actual_steps,
        algorithm=args.algorithm,group_size=args.group_size,
        elapsed_sec=round(time.monotonic()-t0,2),groups=output)


def main():
    args=_parse()
    if _sha_file(SCENARIO)!=EXPECTED_SCENARIO_SHA:
        raise RuntimeError("V157 H1000 scenario SHA drift")
    if _sha_file(ROOT/"uav_network/algorithms/baselines/canonical_continuous.py")!=EXPECTED_LEARNER_SHA:
        raise RuntimeError("Canonical algorithm SHA drift")
    waves=plan_waves(args.checkpoint_paths,capacity=args.capacity,
                     group_size=args.group_size)
    plan=plan_as_json(waves)
    if args.dry_run:
        print(json.dumps(dict(status="PLAN_ONLY",waves=plan,
            warning="Unpaired checkpoint cohorts cannot rank policies by return"),indent=2))
        return 0
    if not all(p.is_file() for p in args.checkpoint_paths):
        raise FileNotFoundError("One or more model checkpoint paths do not exist")
    data=dict(schema="V174_UNPAIRED_CHECKPOINT_POOL",status="STARTED",
        scenario_sha256=EXPECTED_SCENARIO_SHA,algorithm=args.algorithm,
        split=args.split,checkpoint_count=len(args.checkpoint_paths),
        max_envs=args.capacity,group_size=args.group_size,plans=plan,
        statistical_note=("Each checkpoint uses disjoint environment IDs and "
            "thus unpaired worlds. Do not select best checkpoint from this "
            "diagnostic; use identical validation seeds with the standard evaluator."),
        waves=[])
    from scripts.gpu.v174_resource_sampler import ResourceSampler
    monitor=ResourceSampler(pid=os.getpid(),result=args.output,
          envs=args.capacity,sample_period_sec=args.resource_poll_sec)
    stop=threading.Event()
    monitor_errors=[]
    def sample_periodically():
        while not stop.is_set():
            try:
                monitor.sample()
            except (OSError,ValueError,RuntimeError) as exc:
                monitor_errors.append(type(exc).__name__)
            stop.wait(args.resource_poll_sec)
    monitor_thread=threading.Thread(target=sample_periodically,
                  name="v174_resource_probe",daemon=True)
    monitor_thread.start()
    try:
        for i,groups in enumerate(waves):
            data["waves"].append(evaluate_wave(args,groups,args.eval_seed+10000*i))
        data["status"]="COMPLETE" if all(w["status"]=="COMPLETE" for w in data["waves"]) else "INCOMPLETE_SMOKE"
    except Exception as err:
        data["status"]="FAIL"
        data["error_type"]=type(err).__name__
        data["error"]=str(err)
    finally:
        stop.set()
        monitor_thread.join(timeout=10)
        if monitor_thread.is_alive():
            raise RuntimeError("Resource sampler did not stop")
        data["resource_summary"]=monitor.close()
        data["resource_monitor_errors"]=monitor_errors
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(status=data["status"],
        checkpoint_count=data["checkpoint_count"],
        completed_episodes=sum(w["completed_episodes"] for w in data["waves"]),
        expected_episodes=sum(w["expected_episodes"] for w in data["waves"]),
        output=str(args.output),error=data.get("error")),indent=2))
    return 0 if data["status"]=="COMPLETE" or(
        data["status"]=="INCOMPLETE_SMOKE" and args.allow_incomplete_smoke) else 1


if __name__=="__main__":
    raise SystemExit(main())
