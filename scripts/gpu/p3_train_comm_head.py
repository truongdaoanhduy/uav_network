#!/usr/bin/env python3
"""Experimental stochastic REINFORCE head for TX power and application recipient.

Original P01 MATD3/MASAC motion network is FROZEN; this is a separate new
communication policy, not the original canonical RL algorithm. It consumes
only local obs (including HELLO telemetry), local stale-safe route mask.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import sys
import torch
import warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from uav_network.algorithms.baselines.canonical_continuous import (
 CanonicalContinuousMATD3,CanonicalContinuousMASAC)
from scripts.gpu.experimental_power_relay import (
 ExperimentalPowerRelayWorld,PowerRelayActor,local_route_mask,TX_MIN_W,TX_MAX_W)

def run_train(args):
    if args.output.exists():raise ValueError("Output already exists")
    torch.manual_seed(args.seed+123)
    cls=CanonicalContinuousMASAC if args.algorithm=="masac" else CanonicalContinuousMATD3
    motion=cls.load(args.checkpoint,device="cuda:0")
    head=PowerRelayActor(549,hidden=64).to("cuda:0")
    init={k:v.detach().clone() for k,v in head.state_dict().items()}
    optimizer=torch.optim.Adam(head.parameters(),lr=args.lr)
    records=[]
    start=time.perf_counter()
    for it in range(args.iterations):
        params=GPUWorldV80Params.from_yaml(
            ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
            envs=args.envs,device="cuda:0",seed=args.seed+it,
            enable_peer=True,enable_data_mule=True,noise_power_w=args.noise)
        world=ExperimentalPowerRelayWorld(
            params,allow_unverified_shared_frame_power=args.allow_unverified_shared_frame_power)
        lp=[]
        reward=[]
        per_step_delivered=[]
        per_step_power=[]
        per_step_sampled_power=[]
        per_step_peer=[]
        prev_gcs=wp.to_torch(world.network.data["stats_gcs"]).clone().squeeze(-1)
        prev_ack=wp.to_torch(world.network.data["stats_e2e"]).clone().squeeze(-1)
        for t in range(args.rollout_steps):
            raw=wp.to_torch(world.buffers["obs"])
            mask=wp.to_torch(world.buffers["mask"]).float()
            enc=encode_actor_input_torch(raw,mask)
            with torch.no_grad():
                move=motion.act_batch(enc,deterministic=True,return_tensors=True).continuous
            valid=local_route_mask(world.network)
            sel,power,logprob=head.sample(raw,valid,deterministic=False)
            world.step_experiment(
                wp.from_torch(move.contiguous().detach()),
                wp.from_torch(sel.contiguous().detach()),
                wp.from_torch(power.contiguous().detach()))
            after_gcs=wp.to_torch(world.network.data["stats_gcs"]).squeeze(-1)
            after_ack=wp.to_torch(world.network.data["stats_e2e"]).squeeze(-1)
            delivered=(after_gcs-prev_gcs).float()
            acked=(after_ack-prev_ack).float()
            prev_gcs=after_gcs.clone()
            prev_ack=after_ack.clone()
            airtime=wp.to_torch(world.network.data["tx_airtime"])[:,:6].float()*1e-6
            # Power Beta sample is physically ignored on SILENT: control
            # HELLO/ACK continue at base Ptx=100mW.
            actual_tx_power=torch.where(sel==0,torch.full_like(power,0.1),power)
            energy=(actual_tx_power.detach()/0.2*airtime).sum(-1)
            r=delivered+0.3*acked-args.energy_weight*energy
            if int(wp.to_torch(world.network.data["overflow"]).sum().item()) !=0:
                raise RuntimeError("network overflow at iter "+str(it)+" step "+str(t))
            if int(wp.to_torch(world.buffers["failed"]).sum().item()) !=0:
                raise RuntimeError("safety failure at iter "+str(it)+" step "+str(t))
            lp.append(logprob.mean(-1))
            reward.append(r.detach())
            per_step_delivered.append(float(delivered.mean().item()))
            per_step_sampled_power.append(float(power.detach().mean().item()))
            per_step_power.append(float(actual_tx_power.detach().mean().item()))
            per_step_peer.append(int(((sel>=1)&(sel<=6)).sum().item()))
        R=torch.zeros_like(reward[-1])
        returns=[]
        for r in reversed(reward):
            R=r+args.gamma*R
            returns.append(R)
        returns=torch.stack(list(reversed(returns)))
        # Whole-batch centered baseline, not a canonical MATD3/MASAC critic.
        adv=((returns-returns.mean())/(returns.std()+1e-5)).detach()
        lp=torch.stack(lp)
        # A sample is one env-step's six local UAV communication decisions.
        # This is NOT the canonical MATD3/MASAC replay minibatch.
        values=(lp*adv).reshape(-1)
        selected_size=min(int(args.batch_size),int(values.numel()))
        if selected_size == int(values.numel()):
            # Preserve all-sample P3 pilot training exactly; do not consume
            # new random draws when mini-batch already includes all samples.
            loss=-values.mean()
        else:
            selected=torch.randperm(values.numel(),device=values.device)[:selected_size]
            loss=-values[selected].mean()
        optimizer.zero_grad()
        loss.backward()
        gnorm=float(torch.nn.utils.clip_grad_norm_(head.parameters(),5.0).item())
        optimizer.step()
        records.append({
          "iteration":it+1,"policy_gradient_loss":float(loss.item()),
          "gradient_norm_before_clip":gnorm,"mean_power_w":sum(per_step_power)/len(per_step_power),
          "mean_sampled_power_w":sum(per_step_sampled_power)/len(per_step_sampled_power),
          "power_metric_is_effective_after_silent_mask":True,
          "gcs_packet_delivery_per_world_step":sum(per_step_delivered)/len(per_step_delivered),
          "chosen_peer_across_actions":sum(per_step_peer),
          "average_return":float(returns[0].mean().item()),
          "minibatch_env_steps":int(selected_size),
          "finite":bool(torch.isfinite(loss).item())})
        if not records[-1]["finite"]:raise RuntimeError("NaN policy loss")
        print("P3_HEAD_TRAIN",json.dumps(records[-1]),flush=True)
    drift=max(float((head.state_dict()[k]-v).abs().max().item()) for k,v in init.items())
    if drift<=0:raise RuntimeError("Learnable comm policy weights never changed")
    weights=args.output.with_suffix(".pt")
    if weights.exists():raise ValueError("Checkpoint already exists")
    torch.save({"state_dict":head.state_dict(),"seed":int(args.seed),
      "method":"score-function policy gradient on mission ACK packets",
      "source_motion_checkpoint":str(args.checkpoint),
      "tx_power_min_w":TX_MIN_W,"tx_power_max_w":TX_MAX_W,
      "noise_power_w":args.noise,"train_iterations":args.iterations},weights)
    result={"training_method":"Auxiliary REINFORCE communication policy, NOT canonical MATD3/MASAC hybrid RL",
        "algorithm_frozen_motion":args.algorithm,"train_seed":args.seed,
        "envs":args.envs,"rollout_steps_per_iteration":args.rollout_steps,
        "iterations":args.iterations,"total_world_steps":args.rollout_steps*args.iterations,
        "total_experienced_action_rows":args.envs*args.rollout_steps*args.iterations,
        "head_state_max_abs_change":drift,"learning_rate":args.lr,
        "reward":"delta_gcs_packets +0.3 delta_E2E_ACK - energy_weight*PA_J",
        "energy_weight":args.energy_weight,
        "TX_mw_range":[TX_MIN_W*1000,TX_MAX_W*1000],
        "source":str(args.checkpoint),"checkpoint":str(weights),
        "seconds":time.perf_counter()-start,
        "iterations_diagnostics":records,
        "not_a_convergence_claim":True}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print("P3_TRAIN_COMPLETE",json.dumps({k:v for k,v in result.items() if k!="iterations_diagnostics"}),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--envs",type=int,default=64)
    parser.add_argument("--batch-size",type=int,default=4096)
    parser.add_argument("--rollout-steps",type=int,default=24)
    parser.add_argument("--iterations",type=int,default=6)
    parser.add_argument("--seed",type=int,default=44)
    parser.add_argument("--noise",type=float,default=4.0e-11)
    parser.add_argument("--lr",type=float,default=0.001)
    parser.add_argument("--gamma",type=float,default=0.95)
    parser.add_argument("--energy-weight",type=float,default=0.01)
    parser.add_argument("--allow-unverified-shared-frame-power",action="store_true",
        help="Reproduce historical P3 only: variable DATA power also scales HELLO/ACK; not physical-layer validated")
    x=parser.parse_args()
    if x.envs<2 or x.rollout_steps<2 or x.iterations<1 or x.batch_size<1:
        parser.error("Need >=2 envs, >=2 rollout steps and >=1 iteration")
    if not x.allow_unverified_shared_frame_power:
        parser.error("P3 variable power is scientifically blocked: control HELLO/ACK are scaled. "
                     "Only reproduce historical pilot by explicitly passing "
                     "--allow-unverified-shared-frame-power")
    run_train(x)

if __name__=="__main__":main()
