#!/usr/bin/env python3
"""Compare original UavNetSim-v2 SimPy packet events vs actual Warp-v67 event kernel.

Only explicitly matched frame / A2A / first-backoff fixtures can be compared.
The comparison reports exact event matches AND real mismatches. It MUST NOT
emit 'upstream packet parity PASS' when capture, TTL or PHY differs.
"""
from __future__ import annotations
import argparse,json,math
from pathlib import Path


def require(condition: bool, message: object) -> None:
    """Reject invalid scientific evidence even under Python -O / PYTHONOPTIMIZE."""
    if not condition:
        raise ValueError(f"SimPy/Warp verification invariant failed: {message}")


def run_comparison(upstream: dict[str,dict],warp: dict[str,dict]):
    single=upstream["single_312"]
    wsingle=warp["single_312"]
    events=single["timeline_packet_events"]

    def uwhen(kind,packet_type=None,src=None,success=None):
        out=[]
        for item in events:
            if item["type"]!=kind:
                continue
            if packet_type is not None and item.get("packet_type")!=packet_type:
                continue
            if src is not None and item.get("source")!=src:
                continue
            out.append(int(item["time_us"]))
        return out

    def wwhen(kind,case="single_312"):
        return [int(e["time_us"]) for e in warp[case]["tx_start_events"] if e["state"]==kind]

    def wstat_at(case,t,key):
        found=[e for e in warp[case]["timeline"] if e["time_us"]==t]
        require(bool(found), (case, t))
        return found[-1]["stats"][key]

    comparisons={}
    frames=[
      ("single_data_start",uwhen("packet_tx_started","DataPacket"),wwhen("TX")),
      ("single_MAC_ACK_start",uwhen("packet_tx_started","AckPacket"),wwhen("TX_ACK")),
    ]
    for name,lhs,rhs in frames:
        comparisons[name]={"upstream_t_us":lhs,"warp_t_us":rhs,"match":lhs==rhs}
    ack_us=uwhen("packet_rx_succeeded","AckPacket")
    ack_w=[e["time_us"] for e in wsingle["timeline"] if e["stats"]["stats_mac_ack"]>0]
    comparisons["single_MAC_ACK_complete"]={
        "upstream_t_us":ack_us,"warp_first_counter_t_us":[min(ack_w)] if ack_w else [],
        "match":ack_us==([min(ack_w)] if ack_w else [])
    }
    require(all(d["match"] for d in comparisons.values()), comparisons)
    require(upstream["single_1024"]["data_airtime_us"] == 4328, "upstream 1024B airtime")
    require(single["data_airtime_us"] == 312, "matched 312us airtime")
    require(all([wsingle["matched_design"]["data_airtime_us"] == 312,
                 upstream["single_1024"]["frame_bits"] == 8656,
                 single["frame_bits"] == 624]), "packet airtime/frame lengths")
    coll=upstream["collision_312"]
    wc=warp["collision_312"]
    initial_tx=[
       e for e in coll["timeline_packet_events"]
       if e["type"]=="packet_tx_started" and e.get("packet_type")=="DataPacket" and e["time_us"]==70
    ]
    warp_initial=[e for e in wc["tx_start_events"] if e["state"]=="TX" and e["time_us"]==70]
    require(len(initial_tx) == len(warp_initial) == 2, "two synchronized starts")
    succ=[e for e in coll["timeline_packet_events"]
          if e["type"]=="packet_rx_succeeded" and e.get("packet_type")=="DataPacket"
          and e["time_us"]==382]
    failed=[e for e in coll["timeline_packet_events"]
          if e["type"]=="packet_rx_failed" and e.get("packet_type")=="DataPacket"
          and e["time_us"]==382]
    require(len(succ) == 1 and len(failed) == 1, "capture successes/failures")
    require(succ[0]["source"] == 1 and succ[0]["sinr_db"] > 6, "capture success SINR")
    require(failed[0]["source"] == 0 and failed[0]["sinr_db"] < 6, "capture failure SINR")
    require(wstat_at("collision_312", 382, "stats_gcs") == 0, "Warp collision delivery")
    require(not [e for e in wc["tx_start_events"] if e["state"] == "TX_ACK" and e["time_us"] == 392], "unexpected ACK after collision")
    # Distinct RNG preimages after the first slot: alignment preserves
    # first collision at 70us and prevents artificial identical retries.
    seeds=wc["gpu_backoff_rng_initial_seeds"]
    require(seeds["0"] != seeds["1"], "backoff RNG preimages must differ")
    require({"time_us": 1372, "radio": 0, "state": "TX"} in wc["tx_start_events"], "retry event timing")
    ack=upstream["ack_loss_312"]
    wa=warp["ack_loss_312"]
    require(ack["drop_ack"] is True, "original ACK-loss setup")
    require(wa["matched_design"]["simulated_ack_loss_by_reverse_path_gain_zero"] is True, "Warp ACK-loss setup")
    upstream_acktx=ack["summary"]["mac_ack_tx"]
    warp_acktx=len([e for e in wa["tx_start_events"] if e["state"]=="TX_ACK"])
    ttl_drops=[e for e in ack["timeline_packet_events"] if e["type"]=="packet_dropped" and e.get("reason")=="ttl_exceeded"]
    require(upstream_acktx == 2 and len(ttl_drops) >= 1, "upstream ACK/TTL control")
    require(warp_acktx > upstream_acktx, ("Warp ACK count", warp_acktx))
    require(wa["ending_stats"]["stats_retry"] == 5 and wa["ending_stats"]["stats_drop"] == 1, "Warp retry/drop control")

    return {
        "status":"REAL_UPSTREAM_SIMPY_PACKET_TRACE_COMPARISON_COMPLETE_WITH_DOCUMENTED_MISMATCHES",
        "upstream_original_source_used":True,
        "upstream_git_commit":"c2703f24eb58cdb557a5f67ded5c7b0368a964ed",
        "matched_single_packet_312us":comparisons,
        "unmatched_upstream_default_packet_bytes":1024,
        "default_packet_airtime_us_upstream":4328,
        "native_warp_packed_frame_airtime_us":312,
        "simultaneous_collision_capture":{
            "first_tx_time_us":70,
            "frame_end_time_us":382,
            "upstream_first_arrival_success_sources":[int(x["source"]) for x in succ],
            "upstream_first_arrival_failed_sources":[int(x["source"]) for x in failed],
            "upstream_success_sinr_db":succ[0]["sinr_db"],
            "upstream_failed_sinr_db":failed[0]["sinr_db"],
            "warp_gcs_delivered_at_frame_end":wstat_at("collision_312",382,"stats_gcs"),
            "same_packet_outcomes":False,
            "root_cause":"Upstream per-packet interference SINR supports stronger-user capture; Warp rx_lock first-acquired suppresses stronger same-start sender.",
            "can_claim_bit_exact_parity":False,
        },
        "ack_loss_and_ttl":{
            "upstream_mac_ack_frames_before_ttl_drops":upstream_acktx,
            "upstream_ttl_exceeded_drops_after_retries":len(ttl_drops),
            "warp_mac_ack_frames":warp_acktx,
            "warp_mac_retries":wa["ending_stats"]["stats_retry"],
            "warp_mac_drops":wa["ending_stats"]["stats_drop"],
            "same_packet_outcomes":False,
            "root_cause":"Upstream DataPacket.increase_ttl() on every MAC re-TX and Drone.receive enforces hop TTL; Warp packet retry TTL is different; reverse ACK loss injected in both.",
        },
        "actual_upstream_PHY_is_Sionna_RT":False,
        "actual_upstream_PHY_is_A2A_LoS":True,
        "upstream_complete_mobility_routing_processes_run":False,
        "warp_V157_frozen_full_mission_parity":False,
        "canonical_frozen_scenario_unmodified":True,
        "interpretation":"Isolated packet-event parity matches under matched frame/PHY/RNG; deliberate baseline and capture/TTL behavior differ. This evidence INVALIDATES claiming strict UavNetSim packet-level parity.",
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream-dir",type=Path,required=True)
    p.add_argument("--warp-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    cases=["single_1024","single_312","collision_312","ack_loss_312"]
    u={c:json.loads((args.upstream_dir/f"{c}.json").read_text()) for c in cases}
    w={c:json.loads((args.warp_dir/f"{c}.json").read_text()) for c in cases[1:]}
    result=run_comparison(u,w)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
