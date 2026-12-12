#!/usr/bin/env python3
"""V374: controlled 100/500 mW moving-UAV traffic, not a learned-policy comparison.

Per paired seed motion-controller commands are identical. GCS-only mode uses
identical requested recipients; adaptive peer mode uses the same selection rule
but actual recipients can differ with RF power. MAC admission/HELLO discovery/routing may correctly differ
because RF changed. PHY/MAC is the V373 Warp-CPU implementation.
"""
from __future__ import annotations
import argparse,hashlib,json,math,sys
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
import numpy as np
import torch,warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,OneHopWorldV365,hop_mask_v365
from zhang_xue.gpu.kernels.phy_v67 import G0_1M
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE

COUNTERS=("pdr_gcs_requested","pdr_gcs_admitted","pdr_gcs_offered",
          "pdr_gcs_received","stats_gcs","stats_peer","stats_retry",
          "stats_drop","stats_ttl","stats_mac_ack","stats_e2e",
          "source_direct_ack_phy_ok","source_direct_ack_phy_fail",
          "stats_control_generated_v312")
SNR_THRESHOLD=SOURCE["sinr_linear"]
NOISE_W=SOURCE["noise_w"]

def simulate_case(*,seed:int,power_w:float,frame_bytes:int,steps:int,
                  selection:str="gcs_only",speed_mps:float=3.,motion:str="orbit",
                  neighbor82_v377:bool=False):
    if power_w not in (.025,.05,.075,.1,.2,.5) or frame_bytes not in (82,90,110):
        raise ValueError("RF trial requires 25,50,75,100,200 or 500mW and HELLO82/90/110")
    if type(neighbor82_v377) is not bool or (frame_bytes==82)!=neighbor82_v377:
        raise ValueError("V377 82B implies neighbor-only; other frames imply source DSDV")
    if selection not in ("gcs_only","gcs_else_peer"):
        raise ValueError(selection)
    if motion not in ("orbit","radial"):
        raise ValueError(motion)
    if not 1<=steps<=999:
        raise ValueError("Require bounded episode without automatic reset")
    base=make_one_hop_world_v365(envs=1,seed=seed,hello_frame_bytes=frame_bytes,
        ack_power_w=power_w,gcs_hello_power_w=power_w,
        max_events_per_step=16384,neighbor82_v377=neighbor82_v377)
    # Production horizon and battery preflight remain unchanged.
    w=base
    powers=torch.full((1,6),power_w,dtype=torch.float32)
    n=w.network.data
    initial_counters={k:int(n[k].numpy().sum()) for k in COUNTERS}
    totals=dict(
        requested_schedule=0,valid_recipient_requests=0,
        choose_gcs=0,choose_peer=0,
        uav_meters_traveled=0.,uav_battery_j=0.,
        uav_hello_tx_j=0.,uav_data_tx_j=0.,uav_ack_tx_j=0.,
        uav_rx_idle_j=0.,uav_hello_tx_us=0,uav_data_tx_us=0,
        uav_ack_tx_us=0,
        sampled_radio_backoff_or_frozen=0,
        sampled_radio_queue_nonempty=0,
        sampled_radio_busy_state=0,
        sampled_radio_observations=0,
        gcs_snr_eligible_pair_steps=0,gcs_channel_nonzero_pair_steps=0,
        any_snr_eligible_pair_steps=0,any_channel_nonzero_pair_steps=0,
        candidate_peer_mask_steps=0,
    )
    traj_hash=hashlib.sha256()
    cmd_hash=hashlib.sha256()
    counters_per_step=[]
    end_reason=None
    spawn=w.buffers["positions"].numpy()[0,:6,:2].astype(np.float64)
    outward_dirs=spawn / np.maximum(1.e-9,np.linalg.norm(spawn,axis=-1,keepdims=True))
    for t in range(steps):
        # Power-independent commanded target speed/heading; same seed scene.
        vel=w.buffers["velocities"].numpy()[0,:,:2].astype(np.float64)
        if motion=="orbit":
            v_target=np.array([
                speed_mps*math.cos(t*2*math.pi/40.),
                speed_mps*math.sin(t*2*math.pi/40.)],dtype=np.float64)[None,:]
        else:
            v_target=outward_dirs*speed_mps
        cmd=np.clip((v_target-vel)/w.params.a_max_mps2,-1.,1.)
        cmd_f32=cmd.astype(np.float32)
        cmd_hash.update(cmd_f32.tobytes())
        action=wp.from_torch(torch.from_numpy(cmd_f32.reshape(1,6,2)).contiguous())
        mask=hop_mask_v365(w).numpy()[0]
        dest=np.zeros((1,6),dtype=np.int32)
        if selection=="gcs_only":
            dest.fill(7)  # SIX identical GCS application requests / second.
        else:
            for u in range(6):
                if mask[u,7]:
                    dest[0,u]=7
                else:
                    peers=[k for k in range(1,7) if k!=u+1 and bool(mask[u,k])]
                    if peers:
                        dest[0,u]=peers[0]
        totals["requested_schedule"]+=int((dest!=0).sum())
        totals["valid_recipient_requests"]+=sum(
            int(dest[0,u]!=0 and mask[u,dest[0,u]]) for u in range(6))
        totals["choose_gcs"]+=int((dest==7).sum())
        totals["choose_peer"]+=int(((dest>0)&(dest<7)).sum())
        totals["candidate_peer_mask_steps"]+=int(mask[:,1:7].sum())

        before_bat=w.buffers["battery"].numpy()[0].astype(np.float64)
        before_pos=w.buffers["positions"].numpy()[0,:,:2].astype(np.float64)
        w.step_radio_power(action,wp.from_torch(torch.from_numpy(dest).contiguous()),
                           powers,powers)
        if int(n["overflow"].numpy()[0]) or int(w.buffers["step_blocked"].numpy()[0]):
            raise RuntimeError(f"invalid MAC overflow/step blocked: seed={seed} {power_w=} {t=}")
        positions=w.buffers["positions"].numpy()[0]
        traj_hash.update(positions.astype(np.float32).tobytes())
        battery=w.buffers["battery"].numpy()[0].astype(np.float64)
        totals["uav_battery_j"]+=float((before_bat-battery).sum())
        totals["uav_meters_traveled"]+=float(np.linalg.norm(
            positions[:,:2].astype(np.float64)-before_pos,axis=-1).sum())
        airtime=n["tx_airtime"].numpy()[0,:6].astype(np.float64)
        hello=n["hello_tx_airtime_us"].numpy()[0,:6].astype(np.float64)
        data=n["data_tx_airtime_us"].numpy()[0,:6].astype(np.float64)
        ack=airtime-hello-data
        if (ack<-1).any():
            raise RuntimeError("TX categories do not reconcile")
        totals["uav_hello_tx_j"]+=float(
            (hello*1e-6+n["hello_extra_energy_j"].numpy()[0,:6]).sum())
        totals["uav_data_tx_j"]+=float(
            (data*1e-6+n["data_extra_energy_j"].numpy()[0,:6]).sum())
        totals["uav_ack_tx_j"]+=float((ack*1e-6*(.5+power_w/.2)).sum())
        totals["uav_rx_idle_j"]+=float(n["radio_listen_energy_j"].numpy()[0,:6].sum())
        totals["uav_hello_tx_us"]+=int(hello.sum())
        totals["uav_data_tx_us"]+=int(data.sum())
        totals["uav_ack_tx_us"]+=int(ack.sum())

        # These are end-of-second STATE SAMPLES, NOT event-integrated
        # CCA-busy durations or complete collision counts.
        # Only the first n_radio slots are backoff timers. The remaining
        # packed slots hold ACK identity metadata, not extra radios.
        n_radio=int(w.network.dims.n_radio)
        rem=n["backoff_rem"].numpy()[0,:n_radio]
        frozen=n["frozen"].numpy()[0]
        states=n["state"].numpy()[0]
        q_count=n["q_count"].numpy()[0]
        totals["sampled_radio_backoff_or_frozen"]+=int(((rem>0)|(frozen!=0)).sum())
        totals["sampled_radio_queue_nonempty"]+=int((q_count>0).sum())
        totals["sampled_radio_busy_state"]+=int((states!=0).sum())
        totals["sampled_radio_observations"]+=n_radio

        # SNR-only eligibility under actual dynamic geometry and blackout
        # gain. This is NOT actual SINR during simultaneous transmit events.
        gain=n["gain"].numpy()[0].astype(np.float64)
        for src in range(6):
            for dst in range(7):
                if src==dst:
                    continue
                good=bool(gain[src,dst]>0)
                snr_ok=bool(gain[src,dst]*power_w >= NOISE_W*SNR_THRESHOLD)
                totals["any_channel_nonzero_pair_steps"]+=int(good)
                totals["any_snr_eligible_pair_steps"]+=int(snr_ok)
                if dst==6:
                    totals["gcs_channel_nonzero_pair_steps"]+=int(good)
                    totals["gcs_snr_eligible_pair_steps"]+=int(snr_ok)
        counts={k:int(n[k].numpy().sum())-initial_counters[k] for k in COUNTERS}
        if any(v<0 for v in counts.values()):
            raise RuntimeError(f"non-monotone stats {t=}")
        counters_per_step.append(counts)
        if int(w.buffers["done"].numpy()[0]):
            end_reason=f"mission_done_step_{t+1}"
            break
    if not end_reason:
        end_reason="completed_requested_steps"
    final=counters_per_step[-1]
    out=dict(seed=seed,power_w=power_w,frame_bytes=frame_bytes,
        selection=selection,motion=motion,neighbor82_v377=neighbor82_v377,
        steps_executed=len(counters_per_step),
        stop_reason=end_reason,position_sha256=traj_hash.hexdigest(),
        command_sha256=cmd_hash.hexdigest(),
        **totals,**final)
    out["battery_propulsion_and_aux_residual_j"] = (
        totals["uav_battery_j"]-
        totals["uav_hello_tx_j"]-totals["uav_data_tx_j"]-
        totals["uav_ack_tx_j"]-totals["uav_rx_idle_j"])
    out["pdr_offered_to_gcs"] = (
        final["pdr_gcs_received"]/final["pdr_gcs_offered"]
        if final["pdr_gcs_offered"]>0 else None)
    out["pdr_requested_to_gcs"] = (
        final["pdr_gcs_received"]/final["pdr_gcs_requested"]
        if final["pdr_gcs_requested"]>0 else None)
    out["ack_phy_fail_rate"]=(
        final["source_direct_ack_phy_fail"]/
        (final["source_direct_ack_phy_fail"]+final["source_direct_ack_phy_ok"])
        if final["source_direct_ack_phy_fail"]+final["source_direct_ack_phy_ok"] else None)
    return out

def compare(*,seeds=(44,55,66,77),frames=(90,110),steps=240,
            selections=("gcs_only","gcs_else_peer"),motion="orbit"):
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("Need unique seed list")
    runs=[]
    by_group={}
    for size in frames:
        for selection in selections:
            for seed in seeds:
                pair=[]
                for p in (.1,.5):
                    x=simulate_case(seed=seed,power_w=p,frame_bytes=size,
                                    steps=steps,selection=selection,motion=motion)
                    runs.append(x)
                    pair.append(x)
                if pair[0]["position_sha256"]!=pair[1]["position_sha256"] or pair[0]["command_sha256"]!=pair[1]["command_sha256"]:
                    raise RuntimeError(f"Trajectories differ; cannot call paired motion matched: {size=} {seed=} {selection=}")
            for p in (.1,.5):
                group=[x for x in runs if x["frame_bytes"]==size and
                       x["selection"]==selection and x["power_w"]==p]
                sums={}
                for k in COUNTERS+("requested_schedule","valid_recipient_requests",
                         "choose_gcs","choose_peer","uav_meters_traveled",
                         "uav_battery_j","uav_hello_tx_j","uav_data_tx_j",
                         "uav_ack_tx_j","uav_rx_idle_j",
                         "uav_hello_tx_us","uav_data_tx_us","uav_ack_tx_us",
                         "gcs_snr_eligible_pair_steps","gcs_channel_nonzero_pair_steps",
                         "any_snr_eligible_pair_steps","any_channel_nonzero_pair_steps",
                         "sampled_radio_backoff_or_frozen",
                         "sampled_radio_queue_nonempty","sampled_radio_busy_state",
                         "sampled_radio_observations","candidate_peer_mask_steps"):
                    sums[k]=sum(x[k] for x in group)
                sums["pdr_offered"]=(
                    sums["pdr_gcs_received"]/sums["pdr_gcs_offered"]
                    if sums["pdr_gcs_offered"] else None)
                sums["ack_phy_fail_fraction"]=(
                    sums["source_direct_ack_phy_fail"]/
                    (sums["source_direct_ack_phy_fail"]+sums["source_direct_ack_phy_ok"])
                    if sums["source_direct_ack_phy_fail"]+sums["source_direct_ack_phy_ok"] else None)
                sums["propulsion_fraction_percent"]=100*(
                    sums["uav_battery_j"]-sums["uav_hello_tx_j"]-
                    sums["uav_data_tx_j"]-sums["uav_ack_tx_j"]-
                    sums["uav_rx_idle_j"])/sums["uav_battery_j"]
                by_group[f"{size}B_{selection}_{p}W"]=sums
    return dict(schema="V374_CONTROLLED_MOVING_UAV_100MW_500MW",
        models="CPU Warp V373 802.11b DSDV A2A, not live wireless field measurements",
        experiment="Each paired seed has identical motion commands; gcs_only has fixed GCS requests; adaptive mode has same selection rule but recipients and admitted packets can change with RF.",
        power_pairs=[dict(uav_hello_w=p,uav_data_w=p,ack_w=p,gcs_hello_w=p) for p in (.1,.5)],
        seeds=list(seeds),frames=list(frames),steps=steps,selections=list(selections),
        motion=motion,
        max_events_per_step=16384,temperature="not modeled",
        caution="CCA idle/backoff are END-OF-SECOND STATE SAMPLES, not busy-airtime. Pair SNR reach is noise-only eligibility, not concurrent SINR. PDR denominator is network-offered, not fixed app intentions.",
        full_policy_training=False,runs=runs,by_group=by_group)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[44,55,66,77])
    parser.add_argument("--steps",type=int,default=240)
    parser.add_argument("--motion",choices=("orbit","radial"),default="orbit")
    parser.add_argument("--frames",type=int,nargs="+",default=[90,110])
    parser.add_argument("--selections",nargs="+",choices=("gcs_only","gcs_else_peer"),
                        default=["gcs_only","gcs_else_peer"])
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    result=compare(seeds=tuple(a.seeds),frames=tuple(a.frames),steps=a.steps,
                   selections=tuple(a.selections),motion=a.motion)
    if a.output.exists():
        raise ValueError("Refuse to overwrite evidence")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    for key,v in result["by_group"].items():
        print(key,
              "GCS",v["pdr_gcs_received"],
              "requested",v["requested_schedule"],
              "valid",v["valid_recipient_requests"],
              "offered",v["pdr_gcs_offered"],
              "pdr",v["pdr_offered"],
              "retries",v["stats_retry"],
              "drop",v["stats_drop"],
              "ack_fail",v["source_direct_ack_phy_fail"],
              "snr_pairs",v["gcs_snr_eligible_pair_steps"],
              "queue_sample",v["sampled_radio_queue_nonempty"],
              "batteryJ",round(v["uav_battery_j"],3))
    print("EVIDENCE",a.output)
if __name__=="__main__":
    main()
