#!/usr/bin/env python3
"""V134 scenario-only paired 2×2 RF noise × PEER ablation.

Frozen P01 XY motion is computed ONCE from V103/no-peer anchor and broadcast
unaltered to four native V133 Warp worlds. Native default 100 mW PHY.
Communication is nonlearned, locally computed per world from its own obs.
Scientific scope: controlled direct network effect, not independent closed-loop
policy behavior, not UavNetSim-v1 SimPy event parity.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time
import torch
import warp as wp

SRC=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SRC),str(SRC/"research/zhang_xue/src")]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMATD3,CanonicalContinuousMASAC,event_driven_comm_action_torch,
)

ARMS={
    "LOW_PEER_OFF":(4.38957709293155e-13,False),
    "LOW_PEER_ON": (4.38957709293155e-13,True),
    "HIGH_PEER_OFF":(4.0e-11,False),
    "HIGH_PEER_ON": (4.0e-11,True),
}
ACTIVE_CFG=SRC/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"

def get_metrics(world):
    b=world.buffers;n=world.network.data
    w=lambda key:wp.to_torch(b[key])
    x=lambda key:wp.to_torch(n[key])
    done=w("done").bool()
    true=w("gcs_tp_active").sum(-1).float()
    target_count=int(world.params.num_targets) if hasattr(world.params,"num_targets") else 15
    return {
        "steps_min":int(w("episode_step").min().item()),
        "steps_max":int(w("episode_step").max().item()),
        "active_true_targets_gcs_mean":float(true.mean().item()),
        "active_gcs_delivery_pct":float((100.0*true/target_count).mean().item()),
        "full_15_success_fraction_current":float((true>=target_count).float().mean().item()),
        "ever_true_targets_gcs_mean":float(w("gcs_tp").sum(-1).float().mean().item()),
        "gcs_false_targets_ever_mean":float(w("gcs_fp_ever").sum(-1).float().mean().item()),
        "team_coverage_pct_first_visit":float((100.0*(w("team_u_prev")<0.999).float().mean()).item()),
        "mean_battery_j":float(w("battery").mean().item()),
        "packet_to_gcs":int(x("stats_gcs").sum().item()),
        "packet_to_peer":int(x("stats_peer").sum().item()),
        "mac_ack":int(x("stats_mac_ack").sum().item()),
        "end_to_end_ack":int(x("stats_e2e").sum().item()),
        "retries":int(x("stats_retry").sum().item()),
        "packet_drops":int(x("stats_drop").sum().item()),
        "packet_expiries":int(x("stats_ttl").sum().item()),
        "safety_failed_worlds":int(w("failed").sum().item()),
        "network_overflow_worlds":int(x("overflow").sum().item()),
        "done_worlds":int(done.sum().item()),
        "termination_reason_1_safety":int(((w("termination_reason").int()&1)!=0).sum().item()),
        "termination_reason_2_empty":int(((w("termination_reason").int()&2)!=0).sum().item()),
        "termination_reason_4_complete":int(((w("termination_reason").int()&4)!=0).sum().item()),
        "termination_reason_8_timeout":int(((w("termination_reason").int()&8)!=0).sum().item()),
        "obs_finite":bool(torch.isfinite(w("obs")).all().item()),
        "reward_finite":bool(torch.isfinite(w("reward")).all().item()),
        "battery_finite":bool(torch.isfinite(w("battery")).all().item()),
    }

def run(args):
    if args.output.exists():raise ValueError("Output already exists; refuse overwrite")
    torch.manual_seed(9400+args.seed)
    if args.algorithm=="masac":
        motion=CanonicalContinuousMASAC.load(args.checkpoint,device="cuda:0")
    else:
        motion=CanonicalContinuousMATD3.load(args.checkpoint,device="cuda:0")
    worlds={}
    for key,(noise,peer) in ARMS.items():
        params=GPUWorldV80Params.from_yaml(
            ACTIVE_CFG,device="cuda:0",envs=args.envs,seed=args.seed,
            noise_power_w=float(noise),tx_power_w=0.1,
            enable_peer=bool(peer),enable_data_mule=bool(peer))
        worlds[key]=WarpParallelMissionV80(params)
    start_pos=wp.to_torch(worlds["LOW_PEER_OFF"].buffers["positions"])
    start_truth=wp.to_torch(worlds["LOW_PEER_OFF"].buffers["truth"])
    for key,w in worlds.items():
        if not torch.equal(start_pos,wp.to_torch(w.buffers["positions"])):
            raise AssertionError("Initial UAV positions mismatch: "+key)
        if not torch.equal(start_truth,wp.to_torch(w.buffers["truth"])):
            raise AssertionError("Initial target truth mismatch: "+key)
    records=[]
    previous_batt={key:wp.to_torch(w.buffers["battery"]).clone() for key,w in worlds.items()}
    start=time.perf_counter()
    for t in range(args.steps):
        anchor=worlds["LOW_PEER_OFF"]
        raw=wp.to_torch(anchor.buffers["obs"])
        mask=wp.to_torch(anchor.buffers["mask"]).float()
        encoded=encode_actor_input_torch(raw,mask)
        with torch.no_grad():
            xy=motion.act_batch(encoded,deterministic=True,return_tensors=True).continuous
        xy=xy.float().contiguous()
        assert tuple(xy.shape)==(args.envs,6,2)
        if not bool(torch.isfinite(xy).all().item()):
            raise RuntimeError("Nonfinite frozen motion action")
        xy_wp=wp.from_torch(xy)
        for key,world in worlds.items():
            own=encode_actor_input_torch(
                wp.to_torch(world.buffers["obs"]),
                wp.to_torch(world.buffers["mask"]).float())
            disc=event_driven_comm_action_torch(own).int().contiguous()
            world.step(xy_wp,wp.from_torch(disc))
            curr=wp.to_torch(world.buffers["battery"])
            if bool((curr>previous_batt[key]+0.05).any().item()):
                raise RuntimeError("Unexpected battery increase: "+key+" step "+str(t+1))
            previous_batt[key]=curr.clone()
        if ((t+1)%args.log_every==0 or t==0 or t+1==args.steps):
            milestone={"vector_step":t+1,"elapsed_s":time.perf_counter()-start,
                "arms":{key:get_metrics(world) for key,world in worlds.items()},
                "peak_vram_allocated_bytes":torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes":torch.cuda.max_memory_reserved()}
            records.append(milestone)
            for key,meas in milestone["arms"].items():
                if not (meas["obs_finite"] and meas["reward_finite"] and meas["battery_finite"]):
                    raise RuntimeError("Nonfinite state: "+key+" step "+str(t+1))
                if meas["network_overflow_worlds"] or meas["safety_failed_worlds"]:
                    raise RuntimeError("Warp failure/overflow: "+key+" step "+str(t+1))
            print("V134_PAIRED_MILESTONE",json.dumps(milestone,allow_nan=False),flush=True)
    result={
        "purpose":"scenario-only full 2x2 factorial, no learner updates",
        "policy_checkpoint":str(args.checkpoint),
        "algorithm_frozen":args.algorithm,
        "seed":args.seed,"envs":args.envs,
        "steps":args.steps,"horizon_steps":900,
        "tx_power_w_fixed":0.1,"belief_inference":"dempster_shafer",
        "noise_peer_factorial":ARMS,
        "same_XY_actions_broadcast_every_step":True,
        "same_initial_world_and_target_truth":True,
        "natural_closed_loop_treatment_specific_motion":False,
        "is_packet_level_UavNetSim_SimPy_parity":False,
        "is_training_convergence":False,
        "result_final_by_arm":records[-1]["arms"],
        "peak_vram_allocated_bytes":torch.cuda.max_memory_allocated(),
        "elapsed_seconds":time.perf_counter()-start,
        "milestones":records,
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("V134_FACTORIAL_COMPLETE",json.dumps({
        "output":str(args.output),
        "seconds":result["elapsed_seconds"],
        "final":{k:{"GCS_confirmed_mean":v["active_true_targets_gcs_mean"],
                    "packets_gcs":v["packet_to_gcs"],
                    "packets_peer":v["packet_to_peer"],
                    "coverage_pct":v["team_coverage_pct_first_visit"]}
                 for k,v in result["result_final_by_arm"].items()}},allow_nan=False),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--seed",type=int,default=44)
    ap.add_argument("--envs",type=int,default=16)
    ap.add_argument("--steps",type=int,default=120)
    ap.add_argument("--log-every",type=int,default=50)
    ap.add_argument("--output",type=Path,required=True)
    x=ap.parse_args()
    if x.envs<1 or not (1<=x.steps<=900) or x.log_every<1:
        ap.error("envs>0, steps in 1..900, log-every>0")
    run(x)

if __name__=="__main__":main()
