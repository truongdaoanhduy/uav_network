#!/usr/bin/env python3
"""Inspect the *actual* Warp-v67 CUDA MAC state-machine event-by-event, not cleanroom DES.

Controlled matching: fixed position, one DATA frame per UAV, no HELLO,
A2A free-space link gains, per-node injected first-backoff RNG slot, no
learned radio action. Upstream Python Random != Warp LCG, so explicit
first-backoff matching is a controlled intervention, not unchanged seed parity.

Snapshots use the next scheduled time from real GPU deadlines and include
state, queue identity, ACKs, failed sends, counters. No production kernel edits.
"""
from __future__ import annotations
import argparse,hashlib,json,math,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"research/zhang_xue/src")]


def rng_preimage(first_slot: int, *, inclusive: bool, second_slot: int | None = None):
    span=32 if inclusive else 31
    for val in range(300_000):
        nxt=(val*1664525+1013904223)&0xffffffff
        if ((nxt>>16) % span)==first_slot:
            if second_slot is not None:
                x2=(nxt*1664525+1013904223)&0xffffffff
                secondary_span=64 if inclusive else 63
                if ((x2>>16) % secondary_span)!=second_slot:
                    continue
            return val
    raise AssertionError("LCG preimage not found")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--case",choices=("single_312","collision_312","ack_loss_312"),required=True)
    ap.add_argument("--device",default="cuda:0")
    ap.add_argument("--cw-mode",choices=("upstream","frozen"),default="upstream")
    ap.add_argument("--enable-strongest-capture",action="store_true",default=False,
                    help="Opt-in same-slot strongest-SINR capture, default OFF")
    ap.add_argument("--swap-senders",action="store_true",default=False,
                    help="Swap far and near UAV positions to verify index invariance")
    ap.add_argument("--equal-power",action="store_true",default=False,
                    help="Use equal-distance uplinks: both frames should fail SINR threshold")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    import warp as wp
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.state_v67 import (
        PKT_DATA, NEVER_US,ST_IDLE,ST_DIFS,ST_BACKOFF,ST_TX,ST_WAIT_ACK,ST_SIFS,ST_TX_ACK
    )
    states=["IDLE","DIFS","BACKOFF","TX","WAIT_ACK","SIFS","TX_ACK"]
    n=2 if args.case=="collision_312" else 1
    radios=n+1
    gcs=n
    is_ack_loss=args.case=="ack_loss_312"
    is_inclusive=args.cw_mode=="frozen"
    net=WarpCompressedRadioNetworkV67(
        num_envs=1,num_uavs=n,grid_w=2,q_cap=64,
        enable_data_mule=False,enable_peer=False,
        enable_peer_telemetry=False,
        cw_inclusive_upper=int(is_inclusive),
        enable_strongest_capture=args.enable_strongest_capture,
        device=args.device,seed=44)
    def put(name,arr):
        a=net.data[name]
        src=np.asarray(arr)
        if src.shape != a.shape:
            raise AssertionError((name,src.shape,a.shape))
        wp.copy(a,wp.array(src,dtype=a.dtype,device=args.device))
    # Reproduce upstream fixed positions: x=(10+16*r), y=40, z=50.
    if n == 2:
        xs=[10.0,34.0,42.0]  # near sender1 +12.041 dB vs sender0
        if args.swap_senders:
            xs=[34.0,10.0,42.0]  # near sender0, reverse source ordering
        if args.equal_power:
            xs=[10.0,74.0,42.0]  # both senders 32m to GCS
    else:
        xs=[10.0,26.0]
    points=np.array([[xs[r],40.0,50.0] for r in range(radios)],dtype=np.float64)
    gains=np.zeros((1,radios,radios),dtype=np.float32)
    wavelength=299_792_458.0/2.4e9
    for i in range(radios):
        for j in range(radios):
            if i!=j:
                dist=np.linalg.norm(points[i]-points[j])
                gains[0,i,j]=(wavelength/(4*math.pi*dist))**2
    if is_ack_loss:
        gains[0,gcs,:n]=0.0  # controlled reverse-path RF outage, DATA still received
    net.set_channel_gain(gains)
    put("hello_due",np.full((1,radios),NEVER_US,dtype=np.int32))
    put("hello_pending",np.zeros((1,radios),dtype=np.uint8))
    rh=np.full((1,radios,radios),-1,dtype=np.int8)
    rd=np.full((1,radios,radios),127,dtype=np.int8)
    re=np.zeros((1,radios,radios),dtype=np.int32)
    for i in range(n):
        rh[0,i,gcs]=gcs
        rd[0,i,gcs]=1
        re[0,i,gcs]=NEVER_US
    for key,a in (("route_hop",rh),("route_dist",rd),("route_expiry",re)):
        put(key,a)
    qcount=np.zeros((1,radios),dtype=np.uint8)
    qused=np.zeros((1,radios,64),dtype=np.uint8)
    qorder=np.zeros((1,radios,64),dtype=np.uint8)
    qtype=np.zeros((1,radios,64),dtype=np.uint8)
    qsrc=np.zeros((1,radios,64),dtype=np.int8)
    qdst=np.zeros((1,radios,64),dtype=np.int8)
    qentries=np.zeros((1,radios,64),dtype=np.uint8)
    qexp=np.zeros((1,radios,64),dtype=np.int32)
    qpids=np.zeros((1,radios,64),dtype=np.int32)
    qvis=np.zeros((1,radios,64),dtype=np.uint32)
    qrng=net.data["rng"].numpy()
    for i in range(n):
        qcount[0,i]=1;qused[0,i,0]=1;qorder[0,i,0]=0
        qtype[0,i,0]=PKT_DATA;qsrc[0,i,0]=i
        qdst[0,i,0]=gcs;qentries[0,i,0]=1
        qexp[0,i,0]=NEVER_US;qpids[0,i,0]=i+1
        qvis[0,i,0]=1<<i
        first_slot=1 if args.case=="collision_312" else 0
        # Upstream collision seed1584 starts both at slot1 but uses 38/59
        # slots on the second attempt. Do not accidentally synchronize Warp
        # *entire* LCG streams by giving both radios the same seed.
        second_slot=(38,59)[i] if args.case=="collision_312" and not is_inclusive else None
        qrng[0,i]=rng_preimage(first_slot,inclusive=is_inclusive,second_slot=second_slot)
    for name,a in (("q_count",qcount),("q_used",qused),("q_order",qorder),
      ("q_type",qtype),("q_src",qsrc),("q_dst",qdst),("q_entries",qentries),
      ("q_expiry",qexp),("q_pid",qpids),("q_visited",qvis),("rng",qrng)):
        put(name,a)
    # Snapshot after calling REAL step_v67. The time for each step is the next
    # GPU deadline, not an independently implemented MAC transition model.
    metrics=["stats_mac_ack","stats_retry","stats_drop","stats_gcs","stats_e2e",
             "stats_ttl","stats_loop","overflow"]
    def snap():
        data={k:net.data[k].numpy()[0] for k in
              ("now","state","deadline","retries","q_count","active_slot",
               "tx_pkt_id","next_hop","ack_pid","ack_dst","rx_lock","rx_corrupt",
               *metrics)}
        now=int(data["now"])
        radios_state=[{
            "radio":r,"state":states[int(data["state"][r])],
            "deadline_us":int(data["deadline"][r]),
            "retry":int(data["retries"][r]),
            "q_count":int(data["q_count"][r]),
            "active_slot":int(data["active_slot"][r]),
            "tx_pkt_id":int(data["tx_pkt_id"][r]),
            "next_hop":int(data["next_hop"][r]),
            "rx_lock":int(data["rx_lock"][r]),
        } for r in range(radios)]
        return {"time_us":now,"radios":radios_state,
                "stats":{name:int(np.ravel(data[name])[0]) for name in metrics}}
    timeline=[snap()]
    observed=set()
    stop_time=25000 if is_ack_loss else 2500
    # initial 1us to arm t=0 DIFS without doing giant 2500-step stream; probe
    # next event deadlines until stop_time, get exact event times from GPU state.
    net.step(duration_us=1,max_events=10000)
    timeline.append(snap())
    for _ in range(450):
        curr=timeline[-1]
        now=curr["time_us"]
        future=[r["deadline_us"] for r in curr["radios"]
                if now<r["deadline_us"]<NEVER_US]
        if not future:
            break
        when=min(future)
        if when>stop_time:
            break
        net.step(duration_us=when-now,max_events=10000)
        nxt=snap()
        if nxt["time_us"]!=when:
            raise AssertionError(("Warp event time mismatch",when,nxt["time_us"]))
        if any(r["state"] in ("TX","TX_ACK") for r in nxt["radios"]):
            for r in nxt["radios"]:
                if r["state"] in ("TX","TX_ACK"):
                    observed.add((when,r["radio"],r["state"]))
        timeline.append(nxt)
    status=timeline[-1]["stats"]
    if status["overflow"] != 0 or any(x["stats"]["overflow"] != 0 for x in timeline):
        raise ValueError(f"Warp capture probe overflow detected: {status}")
    output={
        "status":"WARP_REAL_GPU_MAC_EVENT_TRACE_PASS",
        "case":args.case,"source_file":"zhang_xue.gpu.kernels.events_v67.step_v67",
        "device":args.device,"cw_mode":args.cw_mode,
        "cw_inclusive_upper":int(is_inclusive),
        "enable_strongest_capture":args.enable_strongest_capture,
        "swap_senders":args.swap_senders,
        "equal_power":args.equal_power,
        "trace_method":"Real Warp-v67 GPU/CPU MAC event kernel. Sample next scheduled deadline; no cleanroom DES or modified MAC kernel.",
        "matched_design":dict(num_senders=n,first_slot=1 if n==2 else 0,
          data_airtime_us=312,mac_ack_airtime_us=120,
          shared_a2a_los_gain=True,hello_disabled=True,
          upstream_mac_first_backoff_rng_overridden=True,
          upstream_payload_byte_count_if_matched=20,
          simulated_ack_loss_by_reverse_path_gain_zero=is_ack_loss),
        "gpu_backoff_rng_initial_seeds":{
            str(i):rng_preimage(1 if n==2 else 0,inclusive=is_inclusive,
                               second_slot=((38,59)[i] if n==2 and not is_inclusive else None))
            for i in range(n)},
        "timeline":timeline,
        "tx_start_events":[{"time_us":t,"radio":r,"state":state} for (t,r,state) in sorted(observed)],
        "ending_stats":status,
        "source_sha256":hashlib.sha256((ROOT/"research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py").read_bytes()).hexdigest(),
        "caveat":"Frozen scenario uses different RF/buildings, payloads, HELLO and queue scheduling; controlled probe is NOT full V157 E2E packet parity.",
    }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:output[k] for k in ("status","case","device","cw_mode","matched_design",
       "tx_start_events","ending_stats")},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
