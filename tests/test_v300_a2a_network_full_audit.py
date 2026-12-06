"""V300 real GPU networking audit provenance and deterministic flow tests.

These tests verify bounded source-defined contracts, NOT full UavNetSim parity.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"docs/V300_A2A_NETWORK_FULL_AUDIT"
PIN="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def original_path()->Path:
    source=os.environ.get("UAVNETSIM_UPSTREAM_SOURCE")
    return Path(source) if source else ROOT/"third_party/UavNetSim"


def require_pinned()->Path:
    src=original_path()
    if not (src/"phy/a2a.py").is_file():
        pytest.fail("Original submodule absent. Run git submodule update --init third_party/UavNetSim")
    sha=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()
    assert sha==PIN
    return src


def load(name):
    path=REPORT/name
    if not path.is_file(): pytest.fail(f"Missing measured artifact {path}")
    return json.loads(path.read_text())


def invoke(pyfile,tmp_path,*args):
    import warp as wp
    if not wp.is_cuda_available():pytest.skip("Real CUDA required")
    output=tmp_path/(pyfile.stem+".json")
    p=subprocess.run([sys.executable,str(pyfile),"--output",str(output),*args],
        cwd=ROOT,env={**os.environ,"PYTHONPATH":f"{ROOT}/research/zhang_xue/src:{ROOT}"},
        capture_output=True,text=True,timeout=125)
    assert p.returncode==0,(p.stdout[-2500:],p.stderr[-3500:])
    return json.loads(output.read_text())


def test_uavnetsim_numeric_contract_is_read_from_pinned_original():
    from scripts.gpu.v300_uavnetsim_network_contract import run
    result=run(require_pinned())
    assert result["selected_channel"]=="uavnetsim_a2a"
    assert result["strict_packet_parity_proven"] is False
    assert len(result["scalar_matches"])==15
    assert len(result["explicit_differences"])>=12
    assert result["peer_enabled"] and result["data_mule_enabled"]


def test_direct_peer_mule_two_hop_actual_cuda(tmp_path):
    result=invoke(ROOT/"scripts/gpu/v300_controlled_a2a_paths.py",tmp_path)
    assert result["status"]=="V300_REAL_CUDA_A2A_DIRECT_PEER_MULE_MULTIHOP_PASS"
    flows={x["case"]:x for x in result["cases"]}
    assert set(flows)=={"direct_GCS","peer_then_mule","multi_hop"}
    assert flows["multi_hop"]["route_origin"]["next_hop_to_gcs"]==1
    assert flows["peer_then_mule"]["timeline"][0]["metrics"]["stats_peer"]==1
    assert flows["peer_then_mule"]["timeline"][-1]["metrics"]["stats_gcs"]==1


def test_blackout_store_reconnect_actual_cuda(tmp_path):
    result=invoke(ROOT/"scripts/gpu/v300_blackout_reconnection.py",tmp_path)
    assert result["status"]=="V300_BLACKOUT_STORE_AND_RECONNECT_PASS"
    assert result["gain_in_blackout_uav_to_gcs"]==0
    assert result["route_in_blackout"]==-1
    assert result["route_after_reconnect"]==6
    assert result["gcs_origin0_cell3_generation"]==3


def test_recorded_1024_world_moving_real_network_splits():
    p=load("mission_e1024_s90.json")
    assert p["status"]=="V300_A2A_GPU_NETWORK_REAL_MISSION_MEASURED"
    assert p["envs"]==1024 and p["steps"]==90
    stats={r["mode"]:r for r in p["results"]}
    assert set(stats)=={"gcs_first","peer_only","gcs_only","silent"}
    a,b,c,d=(stats[x] for x in ["gcs_first","peer_only","gcs_only","silent"])
    assert a["gcs_requests"]>0 and a["peer_requests"]>0
    assert a["gcs_packets_delivered"]>0 and a["peer_packets_delivered"]>0
    assert a["gcs_routes_multihop_uav_frac"]>0
    assert b["peer_packets_delivered"]>0 and b["gcs_packets_delivered"]==0
    assert c["gcs_packets_delivered"]>0 and c["peer_packets_delivered"]==0
    assert d["gcs_packets_delivered"]==0 and d["peer_packets_delivered"]==0
    assert d["last_step_airtime_per_radio_mean_us"]>0 # HELLO still broadcast
    for x in stats.values():
        assert x["phy_model"]=="uavnetsim_a2a"
        assert x["overflow_worlds"]==0
        assert x["pdr_invalid_worlds"]==0
        assert x["gcs_received_over_offered_at_cutoff"]<=1.0
        assert x["pdr_at_cutoff_is_not_matured_10s_cohort"] is True
        assert x["queue_capacity"]==64


def test_same_channel_two_policies_have_different_ds_outcomes():
    results={r["mode"]:r for r in load("mission_e1024_s90.json")["results"]}
    assert results["gcs_first"]["gcs_true_positive_latched_cells"]>0
    assert results["gcs_only"]["gcs_true_positive_latched_cells"]>0
    assert results["peer_only"]["gcs_true_positive_latched_cells"]==0
    assert results["silent"]["gcs_true_positive_latched_cells"]==0
    assert results["gcs_first"]["gcs_cells_received_per_env_mean"]>0
    assert results["gcs_first"]["gcs_latest_age_median_s"] is not None
    assert results["gcs_first"]["gcs_latest_delivery_delay_median_s"] is not None


def test_original_vs_gpu_packet_outcome_some_match_and_ttl_mismatch():
    upstream=load("original_simpy_ack_loss_312.json")
    warp=load("warp_cuda_ack_loss_312.json")
    assert upstream["upstream_commit"]==PIN
    assert warp["cw_inclusive_upper"]==0
    assert warp["strongest_capture_ablation"] is True
    assert upstream["summary"]["data_rx_succeeded"]==5
    assert upstream["summary"]["mac_ack_tx"]==2
    assert warp["ending_stats"]["stats_ttl"]==0
    assert warp["ending_stats"]["stats_retry"]==5
    assert warp["ending_stats"]["stats_drop"]==1
    # Cross-implementation TTL/retry *not* packet-equivalent.
    assert upstream["summary"]["mac_ack_tx"]!=len([
        a for a in warp["tx_start_events"] if a["state"]=="TX_ACK"
    ])
    comparison=load("original_simpy_collision_312.json")
    capture=load("warp_cuda_collision_312.json")
    assert len([x for x in comparison["timeline_packet_events"]
                if x["time_us"]==382 and x["type"]=="packet_rx_succeeded"])==1
    assert len([x for x in capture["timeline"] if x["time_us"]==382 and x["stats"]["stats_gcs"]==1])==1


def test_no_production_kernel_diff_from_frozen_v299_git():
    base=ROOT
    before="f45ade9ad3e74540ef04d576de4060b9dd0e7e50"
    changed=subprocess.check_output([
        "git","-C",str(base),"diff","--name-only",before,"HEAD","--",
        "research/zhang_xue/src/zhang_xue/gpu",
        "uav_network/algorithms",
        "research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml",
        "scripts/gpu/run_v81_real_rollout.py"
    ],text=True).strip()
    assert changed=="",f"Frozen production source modified: {changed}"


def test_three_actual_gpu_scene_seeds_consistent_modes():
    summary=load("THREE_SEED_SWEEP_SUMMARY.json")
    assert [item["seed"] for item in summary["seeds"]]==[44,45,46]
    for item in summary["seeds"]:
        modes=item["mode_results"]
        assert set(modes)=={"gcs_first","gcs_only","peer_only","silent"}
        assert modes["gcs_first"]["gcs_packets_delivered"]>0
        assert modes["gcs_first"]["peer_packets_delivered"]>0
        assert modes["gcs_first"]["gcs_routes_multihop_uav_frac"]>0.20
        assert modes["peer_only"]["gcs_packets_delivered"]==0
        assert modes["silent"]["gcs_packets_delivered"]==0
        assert all(x["overflow_worlds"]==0 for x in modes.values())
        f="mission_e1024_s90.json" if item["seed"]==44 else f"mission_e1024_s90_seed{item['seed']}.json"
        raw={x["mode"]:x for x in load(f)["results"]}
        assert raw["gcs_first"]["gcs_packets_delivered"]==modes["gcs_first"]["gcs_packets_delivered"]
    m=summary["gcs_first_summary"]["packet_drops"]
    assert 20000<m["mean"]<22000 and m["min"]<=m["mean"]<=m["max"]

def test_full_1000_step_gpu_a2a_network_evidence():
    p=load("mission_e1024_s1000_seed44.json")
    assert p["status"]=="V300_A2A_GPU_NETWORK_REAL_MISSION_MEASURED"
    assert p["envs"]==1024 and p["steps"]==1000 and p["seed"]==44
    runs={x["mode"]:x for x in p["results"]}
    assert set(runs)=={"gcs_first","gcs_only"}
    short={x["mode"]:x for x in load("mission_e1024_s90.json")["results"]}
    for mode,r in runs.items():
        assert r["overflow_worlds"]==0 and r["pdr_invalid_worlds"]==0
        assert r["done_worlds"]==1024
        assert r["gcs_packets_delivered"]>short[mode]["gcs_packets_delivered"]
        assert r["gcs_true_positive_latched_cells"]==short[mode]["gcs_true_positive_latched_cells"]
        assert r["gcs_cells_received_per_env_mean"]==short[mode]["gcs_cells_received_per_env_mean"]
        assert r["retry_events"]>0 and r["packet_drops"]>0
        assert r["pdr_at_cutoff_is_not_matured_10s_cohort"] is True
        assert r["phy_model"]=="uavnetsim_a2a"
    assert runs["gcs_first"]["peer_packets_delivered"]>0
    assert runs["gcs_only"]["peer_packets_delivered"]==0
