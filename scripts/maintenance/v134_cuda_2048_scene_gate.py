#!/usr/bin/env python3
"""Full-horizon Warp 2048-env scenario smoke (no learner, no autoresets).

Independent V133 YAML reload; tests batched network MAC, DS belief, reward,
map safety and memory pressure. Does not claim CPU/SimPy packet parity.
"""
from __future__ import annotations
import argparse,json,math,time
from pathlib import Path
import sys
import torch
import warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
CONFIGS={
 "v103":ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
 "v105":ROOT/"research/zhang_xue/configs/scenario_v105_ds_rf_stress_1km.yaml",
}
def measure(w):
 b=w.buffers;n=w.network.data
 v=lambda name:wp.to_torch(b[name])
 c=lambda name:wp.to_torch(n[name])
 pos=v("positions")
 # State includes six physical UAVs and one stationary GCS radio node.
 uav=pos[:,:6,:]
 dist=torch.cdist(uav[...,:2],uav[...,:2])
 eye=torch.eye(6,device=pos.device).bool().unsqueeze(0)
 dist=dist.masked_fill(eye,float("inf"))
 return {
 "step_min":int(v("episode_step").min()),
 "step_max":int(v("episode_step").max()),
 "min_pair_spacing_m":float(dist.min().item()),
 "uav_altitude_min_m":float(uav[:,:,2].min().item()),
 "uav_altitude_max_m":float(uav[:,:,2].max().item()),
 "gcs_fixed_xyz_m":[float(x) for x in pos[0,6,:].tolist()],
 "XY_min_m":float(pos[:,:,:2].min().item()),
 "XY_max_m":float(pos[:,:,:2].max().item()),
 "finite_reward":bool(torch.isfinite(v("reward")).all().item()),
 "finite_obs":bool(torch.isfinite(v("obs")).all().item()),
 "finite_battery":bool(torch.isfinite(v("battery")).all().item()),
 "failed_worlds":int(v("failed").sum().item()),
 "overflow_worlds":int(c("overflow").sum().item()),
 "gcs_packets":int(c("stats_gcs").sum().item()),
 "peer_packets":int(c("stats_peer").sum().item()),
 "mac_retries":int(c("stats_retry").sum().item()),
 "gcs_true_targets_mean":float(v("gcs_tp_active").float().sum(-1).mean().item()),
 "gcs_false_ever_mean":float(v("gcs_fp_ever").float().sum(-1).mean().item()),
 "first_visit_coverage_pct":float(100.0*(v("team_u_prev")<.999).float().mean().item()),
 "energy_remaining_mean_j":float(v("battery").mean().item()),
 "intervention_mean":float(v("intervention").mean().item()),
 "done_worlds":int(v("done").sum().item()),
 "terminations_safety":int(((v("termination_reason").int()&1)!=0).sum().item()),
 "terminations_depleted":int(((v("termination_reason").int()&2)!=0).sum().item()),
 "terminations_full15":int(((v("termination_reason").int()&4)!=0).sum().item()),
 "truncations_900":int(((v("termination_reason").int()&8)!=0).sum().item()),
 "max_cuda_allocated_bytes":int(torch.cuda.max_memory_allocated()),
 "max_cuda_reserved_bytes":int(torch.cuda.max_memory_reserved()),
 }

def run(arg):
 if arg.output.exists():raise ValueError("Refuse overwrite "+str(arg.output))
 params=GPUWorldV80Params.from_yaml(CONFIGS[arg.scenario],envs=arg.envs,
      device="cuda:0",seed=arg.seed)
 assert params.num_uavs==6 if hasattr(params,'num_uavs') else True
 assert params.tx_power_w==.1 and params.horizon==900 and params.static_raw_count
 world=WarpParallelMissionV80(params)
 history=[]
 previous=wp.to_torch(world.buffers["battery"]).clone()
 started=time.perf_counter()
 t=torch.arange(6,device="cuda:0",dtype=torch.float32)
 a=torch.zeros(arg.envs,6,2,device="cuda:0")
 any_ever_early_done=0
 for k in range(arg.steps):
  # Deterministic low-drift local controller (no truth), independent of the
  # network and scenario; checks safety geometry and 1-second MAC dynamics.
  # Small velocities prevent stress benchmark from being a collision challenge.
  a[:,:,0]=(0.03*torch.cos(t[None,:]+k*.025))
  a[:,:,1]=(0.03*torch.sin(t[None,:]+k*.025))
  raw=wp.to_torch(world.buffers["obs"])
  mask=wp.to_torch(world.buffers["mask"]).float()
  encoded=encode_actor_input_torch(raw,mask)
  discrete=event_driven_comm_action_torch(encoded).int().contiguous()
  world.step(wp.from_torch(a.contiguous()),wp.from_torch(discrete))
  batt=wp.to_torch(world.buffers["battery"])
  if bool((batt>previous+0.05).any()):
   raise RuntimeError("Battery increase at step "+str(k+1))
  previous=batt.clone()
  if (k+1)%arg.log_every==0 or k==0 or k+1==arg.steps:
   m=measure(world);m["step"]=k+1;m["time_elapsed_s"]=time.perf_counter()-started
   history.append(m)
   print("V134_CUDA_2048_SCENARIO_MILESTONE",json.dumps(m,allow_nan=False),flush=True)
   if (not m["finite_reward"] or not m["finite_obs"] or not m["finite_battery"]
       or m["failed_worlds"] or m["overflow_worlds"]):
    raise RuntimeError("GPU scenario failed: "+str(m))
   if (m["uav_altitude_min_m"]!=50.0 or m["uav_altitude_max_m"]!=50.0
       or m["XY_min_m"]<0 or m["XY_max_m"]>1000.0
    or any(abs(x-y)>1e-5 for x,y in zip(m["gcs_fixed_xyz_m"],(50.0,50.0,15.0)))):
    raise RuntimeError("3D map contract mismatch: "+str(m))
   if k+1<arg.steps:
    any_ever_early_done=max(any_ever_early_done,m["done_worlds"])
 summary={
  "scenario":arg.scenario,"scenario_yaml":str(CONFIGS[arg.scenario]),
  "seed":arg.seed,"envs":arg.envs,"steps":arg.steps,
  "trajectory":"0.03 normalized coherent XY sine/cosine, local non-oracle, NOT learned",
  "action_dim_continuous":2,"tx_power_fixed_w":.1,
  "DS_only":True,"is_train":False,"is_simpy_parity":False,
  "no_auto_reset":True,"any_early_done_samples":any_ever_early_done,
  "elapsed_seconds":time.perf_counter()-started,
  "histogram_milestones":history,
 }
 arg.output.parent.mkdir(parents=True,exist_ok=True)
 arg.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
 print("V134_CUDA_2048_COMPLETE",json.dumps({"scenario":arg.scenario,"envs":arg.envs,"steps":arg.steps,"seconds":summary["elapsed_seconds"],"output":str(arg.output)}),flush=True)

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--scenario",choices=tuple(CONFIGS),required=True)
 p.add_argument("--envs",type=int,default=2048)
 p.add_argument("--steps",type=int,default=900)
 p.add_argument("--log-every",type=int,default=150)
 p.add_argument("--seed",type=int,default=44)
 p.add_argument("--output",type=Path,required=True)
 v=p.parse_args()
 if v.envs<1 or v.steps<1 or v.steps>900 or v.log_every<1:
  p.error("Invalid envs/steps/log-every")
 run(v)

if __name__=="__main__":main()
