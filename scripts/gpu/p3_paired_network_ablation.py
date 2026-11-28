#!/usr/bin/env python3
"""Paired-network diagnostics on frozen P01 MATD3/MASAC navigation policies.

All arms share the same initial seed and identical XY motion from the
original no-peer, 100mW reference world. Different network state is allowed,
as it is the intervention. No new MARL weights are trained here.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import sys
import time
from dataclasses import asdict
import torch
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.learners.actor_adapter import encode_actor_input_torch
from uav_network.algorithms.baselines.canonical_continuous import (
    CanonicalContinuousMASAC, CanonicalContinuousMATD3,
    event_driven_comm_action_torch,
)
from scripts.gpu.experimental_power_relay import (
    ExperimentalPowerRelayWorld,local_route_mask,TX_MIN_W,TX_MAX_W,radio_tx_dc_energy_j,
    PowerRelayActor,
)

CONFIGS={
    "baseline100_nopeer":(False,0.100,False),
    "power025_nopeer":(False,0.025,False),
    "power050_nopeer":(False,0.050,False),
    "power075_nopeer":(False,0.075,False),
    "peer100":(True,0.100,False),
    "peer025":(True,0.025,False),
    "peer_adaptive":(True,0.100,True),
}

def recipient_heuristic(mask:torch.Tensor)->torch.Tensor:
    # GCS first when dirty and route is valid; else a directly heard,
    # HELLO-validated peer. Choosing peer is application sharing, not a
    # learned arbitrary packet-level next-hop.
    gcs=mask[...,7]
    peers=mask[...,1:7]
    first=peers.long().argmax(-1)+1
    choice=torch.where(peers.any(-1),first,0)
    return torch.where(gcs,7,choice).int().contiguous()

def power_adaptive(raw,recipient):
    # A nonlearned, explicitly heuristic distance-based reference only.
    dist=raw[...,9]
    gcs=recipient==7
    power=torch.where(gcs&(dist<=0.20),0.025,
                      torch.where(gcs&(dist<=0.50),0.05,0.1))
    return power.float().contiguous()

def evaluate_one(algorithm,seed,envs,steps,noise_w,checkpoint,learned_head=None,
                 include_all=True,allow_unverified_shared_frame_power=False):
    cls=CanonicalContinuousMATD3 if algorithm=="matd3" else CanonicalContinuousMASAC
    motion=cls.load(checkpoint,device="cuda:0")
    torch.manual_seed(seed+711)
    worlds={}
    for name,(peer,power,adaptive) in CONFIGS.items():
        if not include_all and name not in ("baseline100_nopeer","peer100"):
            continue
        params=GPUWorldV80Params.from_yaml(
            ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
            envs=envs,device="cuda:0",seed=seed,
            enable_peer=peer,enable_data_mule=peer,
            noise_power_w=float(noise_w))
        # Comparator arms need the SAME application SEND controller.
        # Experimental recipient_heuristic() is a separate action policy,
        # not an isolated PEER/data-mule network intervention.
        world=(WarpParallelMissionV80(params)
               if name in ("baseline100_nopeer","peer100") else
               ExperimentalPowerRelayWorld(
                   params,allow_unverified_shared_frame_power=allow_unverified_shared_frame_power))
        worlds[name]=world
    if learned_head is not None and not allow_unverified_shared_frame_power:
        raise ValueError("Learned variable power requires explicit historical nonparity PHY flag")
    if learned_head is not None:
        params=GPUWorldV80Params.from_yaml(
            ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
            envs=envs,device="cuda:0",seed=seed,
            enable_peer=True,enable_data_mule=True,noise_power_w=float(noise_w))
        worlds["peer_learned"]=ExperimentalPowerRelayWorld(
            params,allow_unverified_shared_frame_power=allow_unverified_shared_frame_power)
    baseline=worlds["baseline100_nopeer"]
    # V135 scientific comparator gate: V134 factorial uses frozen XY motion
    # from V103 LOW-noise no-peer regardless of treatment network noise.
    # Old P3 used the HIGH-noise baseline's obs for motion; high vs low
    # differences changed the trajectory and confounded cross-run comparison.
    motion_reference_noise_w=4.38957709293155e-13
    separate_motion_anchor=abs(float(noise_w)-motion_reference_noise_w)>1e-15
    if separate_motion_anchor:
        motion_params=GPUWorldV80Params.from_yaml(
            ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
            envs=envs,device="cuda:0",seed=seed,enable_peer=False,
            enable_data_mule=False,noise_power_w=motion_reference_noise_w)
        motion_anchor=WarpParallelMissionV80(motion_params)
    else:
        motion_anchor=baseline
    records={name:dict(power_w=[],requested_power_w=[],tx_choice_gcs=0,
                       tx_choice_peer=0,tx_choice_silent=0,
                       reward_sum=0.0,radio_pa_j=0.0,radio_dc_j=0.0,radio_airtime_s=0.0)
             for name in worlds}
    first_positions=wp.to_torch(baseline.buffers["positions"]).clone()
    first_truth=wp.to_torch(baseline.buffers["truth"]).clone()
    assert torch.equal(first_positions,wp.to_torch(motion_anchor.buffers["positions"]))
    assert torch.equal(first_truth,wp.to_torch(motion_anchor.buffers["truth"]))
    for name,world in worlds.items():
        assert torch.equal(first_positions,wp.to_torch(world.buffers["positions"])),name
        assert torch.equal(first_truth,wp.to_torch(world.buffers["truth"])),name
    begin=time.perf_counter()
    for t in range(steps):
        raw=wp.to_torch(motion_anchor.buffers["obs"])
        msk=wp.to_torch(motion_anchor.buffers["mask"]).float()
        encoded=encode_actor_input_torch(raw,msk)
        action=motion.act_batch(encoded,deterministic=True,return_tensors=True)
        xy=action.continuous.to("cuda:0",dtype=torch.float32).contiguous()
        xywp=wp.from_torch(xy)
        # Motion action is computed BEFORE stepping any world and broadcast
        # byte-identically to every treatment.
        for name,world in worlds.items():
            row=records[name]
            if name in ("baseline100_nopeer","peer100"):
                # Both native reference arms apply the identical nonlearned
                # event-driven compact3 action *to their own local observation*.
                # XY is still broadcast from the same frozen P01 motion actor.
                own_raw=wp.to_torch(world.buffers["obs"])
                own_mask=wp.to_torch(world.buffers["mask"]).float()
                own_encoded=encode_actor_input_torch(own_raw,own_mask)
                discrete=event_driven_comm_action_torch(own_encoded).to(torch.int32).contiguous()
                world.step(xywp,wp.from_torch(discrete))
                chosen=torch.where(discrete==1,7,torch.where(discrete==2,2,0))
                row["requested_power_w"].append(0.1)
            else:
                valid=local_route_mask(world.network)
                if name=="peer_learned":
                    with torch.no_grad():
                        ownraw=wp.to_torch(world.buffers["obs"])
                        chosen,pwr,_=learned_head.sample(ownraw,valid,deterministic=True)
                else:
                    chosen=recipient_heuristic(valid)
                    _,pwr_scalar,adaptive=CONFIGS[name]
                    if adaptive:
                        pwr=power_adaptive(wp.to_torch(world.buffers["obs"]),chosen)
                    else:
                        pwr=torch.full((envs,6),pwr_scalar,device="cuda:0")
                chosen=chosen.int().contiguous()
                pwr=pwr.float().contiguous()
                world.step_experiment(xywp,wp.from_torch(chosen),wp.from_torch(pwr))
                row["requested_power_w"].append(float(pwr.mean().item()))
            row["tx_choice_gcs"] += int((chosen==7).sum())
            row["tx_choice_peer"] += int(((chosen>=1)&(chosen<=6)).sum())
            row["tx_choice_silent"] += int((chosen==0).sum())
            row["reward_sum"] += float(wp.to_torch(world.buffers["reward"]).mean().item())
            air=wp.to_torch(world.network.data["tx_airtime"])[:,:6].float()*1e-6
            row["radio_airtime_s"] += float(air.sum().item())
            if name in ("baseline100_nopeer","peer100"):
                tx_w=torch.full((envs,6),0.1,device="cuda:0")
            else:
                # Silent means no app DATA; radio control remains at 100mW.
                tx_w=torch.where(chosen==0,torch.full_like(pwr,0.1),pwr)
            # Report PHYSICAL power applied, not inactive Beta samples under SILENT.
            row["power_w"].append(float(tx_w.mean().item()))
            row["radio_pa_j"] += float(((tx_w)/0.2*air).sum().item())
            row["radio_dc_j"] += float(radio_tx_dc_energy_j(tx_w,air).sum().item())
            if int(wp.to_torch(world.network.data["overflow"]).sum().item())>0:
                raise RuntimeError("Warp network overflow in "+name+" at step "+str(t))
            if int(wp.to_torch(world.buffers["failed"]).sum().item())>0:
                # Keep failed counts in the report; do not claim the trajectory is equivalent
                # past a failed safety shield, as these worlds are no longer valid.
                row["safety_failed_count"] = int(wp.to_torch(world.buffers["failed"]).sum())
                raise RuntimeError("Warp safety failed in "+name+" at step "+str(t))
        if separate_motion_anchor:
            # Keep source trajectory rolling with its own local V103 observation.
            # Uses the SAME XY as all high-noise treatment worlds each step.
            motion_disc=event_driven_comm_action_torch(encoded).to(torch.int32).contiguous()
            motion_anchor.step(xywp,wp.from_torch(motion_disc))
            # Do not claim matched XY after reference world ceases being valid.
            if int(wp.to_torch(motion_anchor.network.data["overflow"]).sum().item())>0:
                raise RuntimeError("motion_anchor Warp network overflow at step "+str(t))
            if int(wp.to_torch(motion_anchor.buffers["failed"]).sum().item())>0:
                raise RuntimeError("motion_anchor Warp safety failed at step "+str(t))
    out={}
    for name,w in worlds.items():
        row=records[name]
        net=w.network.data
        acc=lambda k:int(wp.to_torch(net[k]).sum())
        active=wp.to_torch(w.buffers["gcs_tp_active"]).float()
        total_u=wp.to_torch(w.buffers["team_u_prev"]).float()
        out[name]={
            "packet_gcs_deliveries":acc("stats_gcs"),
            "packet_peer_deliveries":acc("stats_peer"),
            "mac_acks":acc("stats_mac_ack"),
            "e2e_acks":acc("stats_e2e"),
            "mac_retries":acc("stats_retry"),
            "packet_drops":acc("stats_drop"),
            "packet_ttl_expired":acc("stats_ttl"),
            "gcs_confirmed_true_targets_mean":float(active.sum(-1).mean()),
            "team_coverage_proxy_mean":float((total_u<0.999).float().mean()),
            "mean_battery_remaining_j":float(wp.to_torch(w.buffers["battery"]).mean()),
            "mean_reward_per_world_step":row["reward_sum"]/steps,
            "radio_PA_energy_total_j":row["radio_pa_j"],
            "radio_DC_PA_plus_circuit_energy_total_j":row["radio_dc_j"],
            "radio_airtime_total_s":row["radio_airtime_s"],
            "chosen_gcs":row["tx_choice_gcs"],"chosen_peer":row["tx_choice_peer"],
            "chosen_silent":row["tx_choice_silent"],
            "tx_mean_w":sum(row["power_w"])/len(row["power_w"]),
            "tx_requested_mean_w":sum(row["requested_power_w"])/len(row["requested_power_w"]),
            "tx_power_metric_is_effective_after_silent_mask":True,
            "envs":envs,"steps":steps,
        }
    return {"algorithm":algorithm,"seed":seed,"noise_power_w":noise_w,
            "mission_xy_policy_checkpoint":str(checkpoint),
            "matched_initial_topology_and_targets":True,
            "identical_XY_action_given_each_step":True,
            "XY_reference_noise_w":motion_reference_noise_w,
            "XY_reference_from_V103_low_noise":True,
            "separate_low_noise_motion_anchor":bool(separate_motion_anchor),
            "training_of_communication_head":bool(learned_head is not None),
            "nonparity_control_frames_scaled_with_DATA":bool(allow_unverified_shared_frame_power),
            "is_convergence_evidence":False,
            "elapsed_seconds":time.perf_counter()-begin,
            "variants":out}

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--algorithm",choices=("matd3","masac"),required=True)
    a.add_argument("--seed",type=int,default=44)
    a.add_argument("--envs",type=int,default=32)
    a.add_argument("--steps",type=int,default=60)
    a.add_argument("--noise",type=float,default=4.0e-11)
    a.add_argument("--checkpoint",type=Path,required=True)
    a.add_argument("--learned-head",type=Path)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--reduced-arms",action="store_true")
    a.add_argument("--allow-unverified-shared-frame-power",action="store_true",
          help="Historical P3 pilot only: variable power also scales HELLO/ACK control; NOT production PHY parity")
    ns=a.parse_args()
    if ns.output.exists():a.error("Output already exists")
    head=None
    if ns.learned_head:
        head=PowerRelayActor(549).to("cuda:0")
        weights=torch.load(ns.learned_head,map_location="cuda:0",weights_only=True)
        head.load_state_dict(weights["state_dict"])
        head.eval()
    result=evaluate_one(ns.algorithm,ns.seed,ns.envs,ns.steps,ns.noise,
                        ns.checkpoint,head,
                        (not ns.reduced_arms and ns.allow_unverified_shared_frame_power),
                        ns.allow_unverified_shared_frame_power)
    ns.output.parent.mkdir(parents=True,exist_ok=True)
    ns.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("NETWORK_ABLATION",json.dumps({"algorithm":ns.algorithm,
          "seed":ns.seed,"noise":ns.noise,
          "variants":{k:{"gcs":v["packet_gcs_deliveries"],
              "peer":v["packet_peer_deliveries"],
              "energy":v["radio_PA_energy_total_j"],
              "return":v["mean_reward_per_world_step"]}
              for k,v in result["variants"].items()}},indent=2))

if __name__=="__main__":
    main()
