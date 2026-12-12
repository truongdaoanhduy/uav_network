#!/usr/bin/env python3
"""V374 stress microbenchmark: exactly same two-packet offered traffic, 100/500mW.

Actual Warp CSMA/CA, overlapping DATA, ACK, CCA/EIFS decisions.
This is fixed PHY gain microbenchmark (not UAV motion).
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]
import numpy as np,warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import PKT_DATA,NEVER_US
from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE

def set_cells(n,name,items):
    arr=n.data[name].numpy()
    for ix,val in items:
        arr[ix]=val
    wp.copy(n.data[name],wp.array(arr,dtype=n.data[name].dtype,device=n.device))

def packet_pair(*,seed:int,p:float,scenario:str,time_us:int=10000):
    if p not in (.025,.05,.075,.1,.2,.5):
        raise ValueError(p)
    if scenario not in ("strong_overlapping","cca_transition","hidden_terminals",
                        "nlos_100m_weak","nlos_120m_weak",
                        "nlos_150m_weak","nlos_200m_weak"):
        raise ValueError(scenario)
    n=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=2,grid_w=2,q_cap=16,device="cpu",
        seed=seed,routing_profile="dsdv",source_multichannel=False,
        enable_strongest_capture=False,overlap_weighted_sinr_optin=True,
        decouple_wait_ack=True)
    n.dims.data_power_control=1
    n.dims.hello_power_control=1
    n.dims.ack_tx_power_w=p
    for i in range(3):
        set_cells(n,"hello_due",[((0,i),NEVER_US)])
        set_cells(n,"dsdv_purge_due",[((0,i),NEVER_US)])
    for src in (0,1):
        set_cells(n,"data_power_setting",[((0,src),p)])
        set_cells(n,"route_hop",[((0,src,2),2)])
        set_cells(n,"route_dist",[((0,src,2),1)])
        set_cells(n,"route_expiry",[((0,src,2),NEVER_US)])
        for name,ix,val in [
            ("q_count",(0,src),1),
            ("q_used",(0,src,0),1),
            ("q_order",(0,src,0),0),
            ("q_type",(0,src,0),PKT_DATA),
            ("q_src",(0,src,0),src),
            ("q_dst",(0,src,0),2),
            ("q_entries",(0,src,0),1),
            ("q_expiry",(0,src,0),NEVER_US),
            ("q_pid",(0,src,0),src+1000),
            ("q_seq",(0,src,0),src+1000),
            ("q_visited",(0,src,0),1<<src),
            ("q_hops",(0,src,0),0),
        ]:
            set_cells(n,name,[(ix,val)])
    if scenario.startswith("nlos_"):
        distance=int(scenario.split("_")[1].removesuffix("m"))
        signal=(SOURCE["a2a_reference_gain_1m"]*SOURCE["a2a_nlos_loss_linear"] /
                distance**3)
        cross=2e-12
    elif scenario=="hidden_terminals":
        signal=1.0e-10;cross=0.
    elif scenario=="cca_transition":
        signal=1.0e-10;cross=2e-11
    else:
        signal=1e-10;cross=1e-10
    # Matrix same for BOTH P; CCA transition cross-pair 2e-11,
    # while CCA threshold -82dBm means .1W below, .5W above.
    gain=np.array([[[0.,cross,signal],
                    [cross,0.,signal],
                    [signal,signal,0.]]],np.float32)
    n.set_channel_gain(gain)
    ticks=time_us//40
    if ticks==0:
        raise ValueError("invalid time")
    airtime=np.zeros(3,dtype=np.int64)
    samples_backoff=0
    samples_frozen=0
    for _ in range(ticks):
        n.step(duration_us=40,max_events=16384)
        airtime+=n.data["tx_airtime"].numpy()[0].astype(np.int64)
        samples_backoff+=int((n.data["backoff_rem"].numpy()[0,:2]>0).sum())
        samples_frozen+=int((n.data["frozen"].numpy()[0,:2]!=0).sum())
        if n.data["overflow"].numpy()[0]:
            raise RuntimeError("MAC overflow")
    res={key:int(n.data[key].numpy()[0]) for key in (
        "stats_gcs","stats_retry","stats_drop","stats_ttl",
        "source_direct_ack_phy_ok","source_direct_ack_phy_fail",
        "stats_mac_ack","stats_e2e")}
    res.update(seed=seed,power_w=p,scenario=scenario,offered_packets=2,
               sampled_backoff_source_ticks=samples_backoff,
               sampled_frozen_source_ticks=samples_frozen,
               elapsed_us=time_us,source_airtime_us=airtime[:2].tolist(),
               cca_source_received_w=p*cross,cca_threshold_w=SOURCE["cca_w"],
               desired_rx_power_w=p*signal,noise_w=SOURCE["noise_w"])
    return res

def compare(*,seeds=tuple(range(44,64)),scenarios=(
     "strong_overlapping","cca_transition","hidden_terminals",
     "nlos_100m_weak","nlos_120m_weak","nlos_150m_weak","nlos_200m_weak"),powers=(.1,.5)):
    if not powers or any(p not in (.025,.05,.075,.1,.2,.5) for p in powers):
        raise ValueError("Explicit valid power levels required")
    rows=[]
    for scenario in scenarios:
        for seed in seeds:
            for p in powers:
                rows.append(packet_pair(seed=seed,p=p,scenario=scenario))
    summary={}
    for scenario in scenarios:
        for p in powers:
            subset=[v for v in rows if v["scenario"]==scenario and v["power_w"]==p]
            key=f"{scenario}_{p}W"
            out={k:sum(v[k] for v in subset) for k in (
               "stats_gcs","stats_retry","stats_drop","source_direct_ack_phy_ok",
               "source_direct_ack_phy_fail","sampled_backoff_source_ticks",
               "sampled_frozen_source_ticks","offered_packets")}
            out["delivery_fraction"]=out["stats_gcs"]/out["offered_packets"]
            summary[key]=out
    return dict(schema="V374_PACKET_LEVEL_MAC_POWER_STRESS",
        packet_source="2 DATA packets at t=0 from 2 UAVs to common GCS on same channel",
        same_gain_and_generation_schedule=True,
        seeds=list(seeds),scenarios=list(scenarios),powers=list(powers),
        not_a_moving_world=True,
        sample_count_per_arm=len(seeds),
        note="Sampled backoff/frozen states every 40us, NOT event-integrated exact CCA time.",
        rows=rows,by_group=summary)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,default=list(range(44,64)))
    p.add_argument("--scenarios",nargs="+",default=[
        "strong_overlapping","cca_transition","hidden_terminals",
        "nlos_100m_weak","nlos_120m_weak","nlos_150m_weak","nlos_200m_weak"])
    p.add_argument("--powers",type=float,nargs="+",default=[.1,.5])
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=compare(seeds=tuple(a.seeds),scenarios=tuple(a.scenarios),powers=tuple(a.powers))
    if a.output.exists():raise ValueError("Refuse overwrite")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for k,v in result["by_group"].items():
        print(k,v)
    print("RESULTS",a.output)
