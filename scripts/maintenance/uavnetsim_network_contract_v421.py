#!/usr/bin/env python3
"""V300: machine-checked networking contract comparison, UavNetSim pinned source.

Compares public scalar defaults and explicit project extensions, not event-level
equivalence. It always emits documented mismatches rather than marking parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"research/zhang_xue/src")]
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
SCENARIO = ROOT/"research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml"


def run(upstream: Path) -> dict:
    import zhang_xue.gpu.state_v67 as flags
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.layout_v67 import K_V67
    from zhang_xue.gpu.kernels.phy_v67 import G0_1M

    from scripts.maintenance.upstream_source_v421 import verify_upstream_source
    sha = verify_upstream_source(upstream)
    if sha != PIN:
        raise ValueError(f"Wrong upstream version: {sha}")
    params = GPUWorldV80Params.from_yaml(
        SCENARIO,envs=1,device="cpu",seed=44,
        cw_inclusive_upper=0,enable_strongest_capture=True,
        zhang_force_action=True,zhang_reward_no_shield=True,
        scenario_overrides=(
            "w_loc_team=0.0","exploration_reward_mode=ds_ignorance",
            "enable_peer_dissemination=true","enable_data_mule_forwarding=true",
        ),
    )
    params.validate()
    if params.obstacle_model!="uavnetsim_a2a":
        raise ValueError("Effective mission is not UavNetSim A2A")
    if not (params.enable_peer and params.enable_data_mule and params.decentralized_peer_select):
        raise ValueError("Missing local HELLO/peer/data mule feature")
    query = """
import json,sys
sys.path.insert(0,sys.argv[1])
from utils import config as c
names=('TRANSMITTING_POWER','CARRIER_FREQUENCY','BANDWIDTH','BIT_RATE',
 'SINR_THRESHOLD_DB','CCA_THRESHOLD_DBM','DIFS_DURATION','SIFS_DURATION',
 'SLOT_DURATION','CW_MIN','MAX_RETRANSMISSION_ATTEMPT','MAX_QUEUE_SIZE',
 'ACK_PACKET_LENGTH','ACK_TIMEOUT','PACKET_LIFETIME','HELLO_PACKET_LENGTH',
 'ROUTING_PROTOCOL','CHANNEL_MODE','LOS_A2A_MODEL','NLOS_A2A_MODEL')
data={n:getattr(c,n) for n in names}
data['noise_power_w']=c.noise_power_watt()
print(json.dumps(data))
"""
    original = json.loads(subprocess.check_output(
        [sys.executable,"-c",query,str(upstream)],text=True))
    choices = {
        "TRANSMITTING_POWER":params.tx_power_w,
        "CARRIER_FREQUENCY":2.4e9,
        "BANDWIDTH":22e6,
        "BIT_RATE":2e6,
        "SINR_THRESHOLD_DB":params.snr_threshold_db,
        "CCA_THRESHOLD_DBM":params.cca_threshold_dbm,
        "DIFS_DURATION":flags.DIFS_US,
        "SIFS_DURATION":flags.SIFS_US,
        "SLOT_DURATION":flags.SLOT_US,
        "CW_MIN":flags.CW_MIN,
        "MAX_RETRANSMISSION_ATTEMPT":flags.MAX_RETX,
        "ACK_PACKET_LENGTH":flags.TX_MAC_ACK_US /1e6*2e6,
        "ACK_TIMEOUT":flags.ACK_TIMEOUT_US,
        "PACKET_LIFETIME":flags.PKT_TTL_US,
        "noise_power_w":params.noise_power_w,
    }
    comparisons = []
    for key, current in choices.items():
        upstream_val=original[key]
        if not math.isclose(float(current),float(upstream_val),rel_tol=1e-9,abs_tol=0.0):
            raise ValueError(f"Scalar configuration mismatch {key}: {current} vs {upstream_val}")
        comparisons.append({"item":key,"upstream":upstream_val,"project":current,"status":"same_numeric_value"})
    assert original["CW_MIN"] == 31 and params.cw_inclusive_upper == 0
    assert params.enable_strongest_capture
    assert original["LOS_A2A_MODEL"]=="free_space" and original["NLOS_A2A_MODEL"]=="urban"
    assert params.queue_capacity == 64 and original["MAX_QUEUE_SIZE"] == 200
    assert K_V67 == 62 and flags.HELLO_V89_TX_US > (original["HELLO_PACKET_LENGTH"]/original["BIT_RATE"]*1e6)
    assert math.isclose(G0_1M,(299_792_458/(4*math.pi*original["CARRIER_FREQUENCY"]))**2,rel_tol=1e-10)

    intentional = [
        {"item":"channel backend","original_default":original["CHANNEL_MODE"],
         "selected":"UavNetSim source A2A free_space/urban on NVIDIA Warp","status":"explicitly_selected_nondefault_upstream_model"},
        {"item":"CW backoff support","original":"0..CW-1 inclusive with Python random.Random",
         "project":"0..CW-1 inclusive with SplitMix64","status":"support_matched_not_rng_stream_parity"},
        {"item":"capture","original":"post-frame SINR and overlapping airtime",
         "project":"simultaneous strongest-lock capture, peak interference","status":"partial_semantics_not_packet_event_parity"},
        {"item":"routing protocol","original":"DSDV exists; original repo default is Greedy",
         "project":"HELLO path-vector distance table with path-mask","status":"non_equivalent_routing"},
        {"item":"queue_capacity_packets_per_radio","original":original["MAX_QUEUE_SIZE"],
         "project":params.queue_capacity,"status":"different_buffer_capacity"},
        {"item":"HELLO airtime_us","original":original["HELLO_PACKET_LENGTH"]/original["BIT_RATE"]*1e6,
         "project":flags.HELLO_V89_TX_US,"status":"extended_telemetry_message"},
        {"item":"DATA payload","original":"1024B default in UavNetSim",
         "project":"max 62 x 8B Dempster-Shafer evidence + custom headers","status":"different_application_and_packet_format"},
        {"item":"ACK semantics","original":"MAC ACK + hop TTL increases at each transmit",
         "project":"MAC ACK + app E2E ACK watermark, hop TTL distinct; V297 mismatch","status":"different_retry_hop_ttl"},
        {"item":"GCS","original":"network simulator models drones; no fixed GCS evidence server by default",
         "project":"seventh fixed radio (0,0,0) with DS fusion/confirmation","status":"scenario_extension"},
        {"item":"blackout","original":"optional 3D geometry, radio model; no exact V298 hard circle map",
         "project":"3 hard outage circles disable channel links when UAV inside","status":"scenario_extension"},
        {"item":"packet scheduler","original":"SimPy process/resource with per-frame SINR evaluation",
         "project":"Warp event machine; 1024 envs parallel","status":"different_execution_semantics"},
        {"item":"E2E DATA generation","original":"generic packets",
         "project":"per-origin/cell DS generation, dedup, app ACK, store/carry",
         "status":"new_application_not_upstream"},
    ]
    files = [
        "phy/a2a.py","phy/channel.py","mac/csma_ca.py",
        "routing/dsdv/dsdv.py","utils/config.py",
    ]
    source_hashes = {
        f: hashlib.sha256((upstream/f).read_bytes()).hexdigest() for f in files
    }
    return {
        "status":"V300_PINNED_UAVNETSIM_SCALAR_VALUES_PASS_WITH_EXPLICIT_NONPARITY",
        "upstream_commit":sha,
        "selected_world_scenario":str(SCENARIO.relative_to(ROOT)),
        "selected_channel":"uavnetsim_a2a",
        "cw_inclusive_upper":params.cw_inclusive_upper,
        "capture_enabled":params.enable_strongest_capture,
        "peer_enabled":params.enable_peer,
        "data_mule_enabled":params.enable_data_mule,
        "decentralized_peer_select":params.decentralized_peer_select,
        "scalar_matches":comparisons,
        "explicit_differences":intentional,
        "strict_packet_parity_proven":False,
        "source_sha256":source_hashes,
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,default=ROOT/"third_party/UavNetSim")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=run(a.upstream)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")
    print(out["status"],len(out["scalar_matches"]),"matched scalar values,",
          len(out["explicit_differences"]),"documented differences",flush=True)


if __name__=="__main__":
    main()
