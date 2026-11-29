"""Source-derived fixtures from real original UavNetSim Simulator, three seeds.

Original upstream Simulator and original scene are run in an external pinned
checkout; these tests verify recorded statistics and scope, not causal
equivalence against the frozen V157 multi-UAV simulation.
"""
from __future__ import annotations
import json
from pathlib import Path

REF=Path(__file__).resolve().parent/"fixtures/v163_full_original_upstream_summary.json"


def test_full_upstream_simulator_three_seed_reports_and_real_modules():
    data=json.loads(REF.read_text())
    assert set(data)=={"44","45","46"}
    expected=[(44,36,35,316,2),(45,32,32,325,5),(46,30,30,216,0)]
    for seed,generated,delivered,packet_events,collisions in expected:
        d=data[str(seed)]
        assert d["source_sha"]=="c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
        assert d["nodes"]==3 and d["duration_s"]==2.0
        assert d["real_original_drone_routing_mac_phy_channel"] is True
        assert d["channel_mode"]=="a2a"
        assert d["metrics"]["generated"]==generated
        assert d["metrics"]["delivered"]==delivered
        assert d["event_count_packet"]==packet_events
        assert d["metrics"]["collisions"]==collisions


def test_original_full_upstream_not_identical_to_frozen_V157_case():
    from pathlib import Path
    import yaml
    cfg=yaml.safe_load((REF.parents[2]/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml").read_text())
    full=json.loads(REF.read_text())
    assert cfg["num_uavs"]==6
    assert cfg["num_targets"]==15
    assert cfg["map_size_m"]==1000.0
    assert full["44"]["nodes"]==3
