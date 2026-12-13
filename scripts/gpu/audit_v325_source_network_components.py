#!/usr/bin/env python3
"""V325: check EXACT pinned UavNetSim source vs effective V323/V324 production radio.

Not the historical frozen V313 config and not proof of SimPy↔Warp full parity.
Produces a source-backed component/extension/remaining-gap matrix. All claims
about the pinned original are verified against local upstream source checkout.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/zhang_xue/src")]
UPSTREAM = ROOT / "third_party" / "UavNetSim"
PIN = "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"


def _must_contain(rel: str, *tokens: str) -> None:
    content = (UPSTREAM / rel).read_text()
    missing = [token for token in tokens if token not in content]
    if missing:
        raise RuntimeError(f"Pinned original {rel} missing expected source contract {missing}")


def _class_names() -> set[str]:
    result = set()
    for f in UPSTREAM.rglob("*.py"):
        if ".git" in f.parts or "__pycache__" in f.parts:
            continue
        root = ast.parse(f.read_text(encoding="utf-8-sig"))
        result.update(n.name for n in ast.walk(root) if isinstance(n, ast.ClassDef))
    return result


def _entry(component: str, *, source: str | None, choice: str,
           reason: str, distinction: str, remaining: str, evidence: str) -> dict:
    return dict(
        component=component, available_in_pinned_original=source is not None,
        original_source_file=source, treatment=choice, why=reason,
        source_vs_project_boundary=distinction, unresolved=remaining,
        evidence=evidence,
    )


def audit() -> dict:
    from scripts.gpu.train_fullflow import (
        SCENARIO, PROFILE, canonical_network_overrides, verify_profile_source,
    )
    from scripts.gpu.v311_uavnetsim_single_source import verify_v311_single_source
    from zhang_xue.communication.uavnetsim_borrowed_v311 import SOURCE, SOURCE_HASHES
    from zhang_xue.communication.common import HELLO_TELEMETRY_BYTES, APP_HEADER_B, ENTRY_WIRE_B
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.state_v67 import (
        SOURCE_PHY_ACK_CAP, DSDV_CTRL_CAP, DSDV_SEEN_CAP,
        SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2,
        SOURCE_CHANNEL_OVERLAP_LIMIT, UPSTREAM_HELLO_US, HELLO_V89_TX_US,
    )

    from scripts.gpu.v309_uavnetsim_borrowed_contract import verify_pinned_upstream_files
    pinned,_=verify_pinned_upstream_files(ROOT)
    if pinned != PIN or SOURCE["source_pin"] != PIN:
        raise RuntimeError(f"Original UavNetSim pin mismatched: {pinned!r}")
    status = subprocess.run(
        [sys.executable, str(ROOT / "scripts/gpu/generate_v311_uavnetsim_source.py"), "--check"],
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    if status.returncode:
        raise RuntimeError("Original UavNetSim source snapshot changed: "
                           + status.stdout[-500:] + status.stderr[-500:])
    for path, tokens in {
        "phy/channel.py": ("def _evaluate(", "def is_busy_for(", "def _channel_overlaps("),
        "phy/a2a.py": ("def path_gain(",),
        "phy/sionna_rt.py": ("class A2AChannelModel", "class OnlineSionnaRtChannelModel"),
        "allocation/channel_assignment.py": ("available_channels = [1, 6, 11]",),
        "mac/csma_ca.py": ("class CsmaCa", "def mac_send(", "def wait_ack("),
        "entities/drone.py": ("class Drone", "def feed_packet(", "def packet_coming("),
        "entities/packet.py": ("class DataPacket", "class AckPacket"),
        "routing/dsdv/dsdv.py": ("class Dsdv", "def check_waiting_list(", "def packet_reception("),
        "routing/dsdv/dsdv_routing_table.py": ("class DsdvRoutingTable",),
        "scene/airspace.py": ("class Airspace", "def has_line_of_sight(", "def _terrain_collision("),
        "energy/energy_model.py": ("class EnergyModel",),
        "simulator/metrics.py": ("class Metrics", "def snapshot("),
    }.items():
        _must_contain(path, *tokens)

    classes = _class_names()
    if any(name.lower() in ("gcs", "groundstation", "ground_station", "base_station")
           for name in classes):
        raise RuntimeError("Source acquired an explicit ground station class; reassess extension")
    source_identifiers = "\n".join(
        str(item) for f in UPSTREAM.rglob("*.py") for item in (
            re.findall(r"(?<!\w)(?:blackout|age_of_information|dempster_shafer)(?!\w)",
                       f.read_text(), re.IGNORECASE)
        )
    )
    if source_identifiers:
        raise RuntimeError("Source acquired blackout/DS/AoI marker; reassess absence claim")

    profile = verify_profile_source()
    params = GPUWorldV80Params.from_yaml(
        SCENARIO, envs=1, device="cpu", seed=PROFILE.seed,
        **canonical_network_overrides(),
        strict_braking_terminate=False, emit_pooled_observation=False,
        zhang_force_action=True, zhang_reward_no_shield=True,
        source_multichannel=True, gcs_rf_antenna_height_m=1.5,
    )
    verify_v311_single_source(ROOT, params)
    assert PROFILE.actor_obs == "zhang_eq26_footprint95"
    assert params.obs_schema_v2 is True
    assert params.enable_peer is False and params.enable_data_mule is False
    import yaml
    raw_scenario = yaml.safe_load(SCENARIO.read_text())
    assert (raw_scenario["num_uavs"], params.num_buildings, params.num_blackouts, params.num_targets) == (6, 10, 3, 15)
    assert raw_scenario["grid_w"] == 20
    assert params.queue_capacity == SOURCE["queue_cap"] == 200
    assert params.obstacle_model == "uavnetsim_a2a"
    assert params.routing_profile == "dsdv"
    assert params.data_frame_profile == "uavnetsim_plus_ds_app"
    assert (SOURCE_CH_0, SOURCE_CH_1, SOURCE_CH_2) == (1,6,11)
    assert SOURCE_CHANNEL_OVERLAP_LIMIT == 5
    assert HELLO_V89_TX_US == UPSTREAM_HELLO_US + HELLO_TELEMETRY_BYTES * SOURCE["us_per_byte"]
    assert SOURCE_PHY_ACK_CAP == 8

    src_default = {
        "routing": SOURCE["default_routing_protocol"],
        "channel_backend": SOURCE["default_channel_mode"],
        "channel_choices": list(SOURCE["channel_choices_80211b"]),
        "channel_overlap_abs_delta_lt": SOURCE["channel_overlap_delta_limit"],
        "hello_airtime_us": SOURCE["hello_airtime_us"],
        "hello_bytes": SOURCE["hello_packet_bytes"],
        "queue_capacity": SOURCE["queue_cap"],
    }
    config = {
        "routing": params.routing_profile,
        "channel_backend": params.obstacle_model,
        "channels": [SOURCE_CH_0,SOURCE_CH_1,SOURCE_CH_2],
        "CCA_dbm": SOURCE["cca_dbm"],
        "SINR_threshold_db": SOURCE["sinr_db"],
        "GCS_logical_xyz_m": [params.gcs_x_m,params.gcs_y_m,params.gcs_z_m],
        "GCS_RF_antenna_ablation_xyz_m": [params.gcs_x_m,params.gcs_y_m,
                                          params.gcs_z_m + params.gcs_rf_antenna_height_m],
        "num_uavs": raw_scenario["num_uavs"],
        "num_targets": params.num_targets,
        "num_buildings": params.num_buildings,
        "num_blackouts": params.num_blackouts,
        "environment_grid": [raw_scenario["grid_w"],raw_scenario["grid_w"]],
        "uav_alt_m": params.uav_alt_m,
        "source_hello_airtime_us": UPSTREAM_HELLO_US,
        "mission_hello_airtime_us": HELLO_V89_TX_US,
        "extra_hello_telemetry_bytes": HELLO_TELEMETRY_BYTES,
        "why_peer_hello_even_when_peer_DS_off": "Actor Eq26 footprint95 consumes peer pose/velocity; peer DS dissemination disabled is independent",
        "source_application_header_bytes": 0,
        "project_DS_application_header_bytes": APP_HEADER_B,
        "project_DS_record_bytes": ENTRY_WIRE_B,
        "project_DS_entries_per_packet_max": params.packet_entries_per_frame,
        "source_PHY_ack_concurrent_limit": None,
        "Warp_PHY_ack_concurrent_limit_per_radio": SOURCE_PHY_ACK_CAP,
        "source_multichannel": True,
        "ACK_PDR_metrics_not_interchangeable": True,
        "prior_V314_audit_note": "V314 intentional_source_deviations list reflects frozen V313; its single-channel/one-ACK claims are STALE for V325",
        "source_rng_mt19937_bit_exact": False,
        "total_SimPy_Warp_behavior_proven": False,
        "20k_episode_convergence_proven": False,
    }

    rows=[
        _entry("Channel PHY: RF power, CCA, SINR, independent frames",
               source="phy/channel.py; phy/phy.py",
               choice="PORT_SOURCE_TO_WARP",reason="CPU SimPy frame schedules cannot be run per-event in 1024 simultaneous Warp environments at comparable cost",
               distinction="Uses pinned frame overlap and co-channel power. Multi-frame ACK cap8/radio and SimPy timestamp ties still diverge",
               remaining="SimPy exhaustive timestamp parity, >8 concurrent ACK cap, GPU V325 validation",
               evidence="tests/test_v324_randomized_source_channel_cca.py; tests/test_v324_randomized_source_multi_ack_sinr.py"),
        _entry("802.11b channel selector",
               source="allocation/channel_assignment.py",
               choice="PORT_SOURCE_TO_WARP",reason="Original 1,6,11 options are native; choose on new DATA/HELLO, keep on relay/retry/ACK",
               distinction="Warp SplitMix64 rather than Python random.Random; same choices not same bits",
               remaining="Bit-exact MT stream only if needed; cross-run statistical equivalence not yet verified",
               evidence="tests/test_v323_packet_channel_lifecycle.py"),
        _entry("CSMA/CA DCF queue, buffer, backoff, retry, ACK",
               source="mac/csma_ca.py; entities/drone.py; entities/packet.py",
               choice="PORT_SOURCE_TO_WARP",reason="Source mac_send coroutine, buffer Resource(1), 10us feed/600ms waiting cannot execute inside CUDA Warp kernel",
               distinction="Same source timer values/verified bounded packet traces; GPU ring-queue and event dispatch are custom",
               remaining="Arbitrary SimPy scheduling/order and capacity proof; queued-control order at simultaneous timestamps",
               evidence="tests/test_v324_source_frozen_backoff_50seeds.py; tests/test_v316_original_multiflow_source_parity.py"),
        _entry("DSDV seq/HELLO/purge/waiting-list and relay",
               source="routing/dsdv/dsdv.py; routing/dsdv/dsdv_routing_table.py; routing/dsdv/dsdv_packet.py",
               choice="PORT_SOURCE_TO_WARP",reason="DSDV selected from real upstream protocol, not a custom HELLO-DV substitute",
               distinction=f"Same periodic/triggered concept, queue{DSDV_CTRL_CAP}/seen{DSDV_SEEN_CAP}/retry512 bounded fail-closed",
               remaining="Exact source event interleavings, >bound messages, same-time HELLO triggers",
               evidence="tests/test_v315_dsdv_event_parity.py; tests/test_v320_dsdv_exact_trigger_dedup.py"),
        _entry("A2A LoS/NLoS and 3D building radio occlusion",
               source="phy/a2a.py; phy/sionna_rt.py; scene/airspace.py",
               choice="PORT_SOURCE_TO_WARP",reason="Official A2A is a supported channel model; avoid replacing with rooftop knife edge or unrelated Sionna RT automatically",
               distinction="10 rectangular polygons are subset of source polygon footprints; no DEM terrain in current flat mission",
               remaining="Arbitrary polygons/DEM not supported in optimized kernel; per-packet 100ms/1m snapshot refresh differs if moving during MAC tick",
               evidence="tests/test_v314_a2a_source_numeric.py; tests/test_v325_blackout_building_gcs.py"),
        _entry("Static GCS station and its 1.5m antenna",
               source=None,choice="EXTEND_MISSION_WITH_SOURCE_RADIO",
               reason="Original defines Drone network nodes but no GroundStation/GCS class. Mission requires fixed receiver/DS fusion, non-flying and without propulsion energy",
               distinction="Static node id6 uses source A2A/channel/MAC/DSDV, GCS logical z0, RF antenna z1.5m is a project ablation NOT original default",
               remaining="A2A-to-ground physical validity unverified; compare z0/z1.5 or measured A2G as labelled sensitivity test",
               evidence="tests/test_v323_gcs_rf_antenna_source.py; tests/test_v325_blackout_building_gcs.py"),
        _entry("Deterministic no-network blackout overlay",
               source=None,choice="EXTEND_SCENARIO_ONLY",
               reason="Original Airspace has buildings and terrain, not an explicit blacked-out radio service region",
               distinction="Project forces gain=0 for links with either endpoint in a blackout; blackout overlaps building/target permitted",
               remaining="Not physically derived from LoS; explicitly cite binary blackout as experimental assumption",
               evidence="tests/test_v325_blackout_building_gcs.py"),
        _entry("Dempster-Shafer target sensing and application payload",
               source=None,choice="EXTEND_APPLICATION_ONLY",
               reason="Original app generates generic random payload packets, not Pd/Pf sensing, DS grid evidence or application freshness",
               distinction="Keep original IP/MAC/PHY headers and add 12B DS app header + 8B per DS record; never describe extra payload as source default",
               remaining="End-to-end provenance/DS correctness to prove separately from source PHY",
               evidence="research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py; tests/test_v305_e2e_window.py"),
        _entry("Hop ACK versus DS application E2E ACK",
               source="routing/dsdv/dsdv.py",
               choice="SOURCE_HOP_ACK_PLUS_PROJECT_E2E_EXTENSION",
               reason="Dsdv.packet_reception already implements per-hop AckPacket via direct PHY; ACK for DS ledger fusion is a different contract absent upstream",
               distinction="Source hop ACK admits packet at next node, application E2E ACK proves dest-specific evidence accepted/updated",
               remaining="Need exhaustive lost/delayed/reordered application E2E ACK tests, watermark and no-phantom-ACK invariant",
               evidence="tests/test_v304_forwarding_ack_custody.py; tests/test_v305_gpu_ack_e2e.py"),
        _entry("PDR/delay/throughput/routing load",
               source="simulator/metrics.py",
               choice="REUSE_DEFINITIONS_WITH_DISTINCT_APP_METRICS",
               reason="UavNetSim has generic unique DATA delivered PDR/E2E/hop count; DS app delivery/coverage are distinct scientific metrics",
               distinction="Do not confuse source packet PDR with fraction of DS cells correctly confirmed at GCS",
               remaining="Cross-check packet denominator/source metrics vs project GCS-only delivered cohorts and research coverage",
               evidence="simulator/metrics.py; scripts/gpu/episode_metrics_v87.py"),
        _entry("UAV mobility/energy",
               source="mobility/; energy/energy_model.py",
               choice="DO_NOT_REPLACE_MISSION_DYNAMICS",
               reason="Original has 3D random mobility/rotary energy; mission deliberately uses Zhang force action and sensing reward",
               distinction="Network source can inform RF airtime/tx energy; route choice must not overwrite Zhang RL motion",
               remaining="Validate per-packet RF energy ↔ tx_airtime and benchmark mobility/energy as separate ablations",
               evidence="energy/energy_model.py; research/zhang_xue/src/zhang_xue/gpu/mission_v80.py"),
        _entry("Alternative routing/MAC (Greedy, TDMA, ALOHA)",
               source="routing/greedy/greedy.py; mac/tdma.py; mac/pure_aloha.py",
               choice="AVAILABLE_NOT_SELECTED",
               reason="Source supplies alternatives; experiment fixes DSDV + CSMA/CA for one comparable baseline",
               distinction="Ablate separately only with scenario/experiment identity changed",
               remaining="Not a missing source functionality; no automatic switching",
               evidence="third_party/UavNetSim/routing/greedy/greedy.py; third_party/UavNetSim/mac/tdma.py"),
    ]

    return {
        "scope":"PINNED_ORIGINAL_SOURCE_MODULE_COVERAGE_AND_EFFECTIVE_V325_NETWORK_PORT; NOT EXHAUSTIVE_SIMPY_EQUIVALENCE",
        "source_original_commit":pinned,
        "guarded_source_files":len(SOURCE_HASHES),
        "source_default":src_default,
        "effective_mission":config,
        "source_checked_classes":sorted(list(classes)),
        "source_code_contract_status":"PASS",
        "audited_branch":(subprocess.check_output(
            ["git","-C",str(ROOT),"branch","--show-current"],text=True,
        ).strip() if (ROOT/'.git').exists() else 'verified_source_archive_no_git'),
        "source_policy":rows,
        "high_risk_remaining":[
            "SimPy simultaneous event ordering and source wait/ACK coroutine interleavings are not exhaustively equivalent",
            f"Original source unbounded control queue versus Warp cap{DSDV_CTRL_CAP} FIFO, ACK{SOURCE_PHY_ACK_CAP}, seen{DSDV_SEEN_CAP}, attempt512; fail-closed above capacity",
            "Python MT19937 per-node versus independent Warp SplitMix64; not bit-for-bit",
            "No measured A2G model for stationary GCS, no terrain mesh in flat mission",
            "DS payload and per-destination E2E ACK correctness not provided by UavNetSim and need own end-to-end invariants",
            "V325 GPU CUDA parity and 20k-episode convergence are NOT run/proven",
        ],
        "historical_V314_intentional_deviations_list_not_authoritative_for_V325":True,
    }


def main(argv: list[str] | None = None) -> int:
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args(argv)
    obj=audit()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    print("V325_SOURCE_COMPONENT_AUDIT_PASS",
          "source_contract",obj["source_code_contract_status"],
          "components",len(obj["source_policy"]),
          "output",a.output)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
