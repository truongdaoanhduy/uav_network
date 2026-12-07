"""V325 ensure the source-based networking report describes the RUNNING V323/324 scenario.

Prior V314 audit was written for frozen V313 and its static deviations text
incorrectly says 'single channel' and 'one ACK' after the V323 additions.
This test prevents silently advertising an obsolete description as current.
"""
from __future__ import annotations

from scripts.gpu.audit_v325_source_network_components import audit


def test_current_80211b_dsdv_a2a_source_policy_is_effective_not_historical():
    data = audit()
    assert data["source_code_contract_status"] == "PASS"
    assert data["guarded_source_files"] >= 18
    assert data["historical_V314_intentional_deviations_list_not_authoritative_for_V325"] is True
    cfg = data["effective_mission"]
    original = data["source_default"]
    assert data["source_original_commit"] == "c2703f24eb58cdb557a5f67ded5c7b0368a964ed"
    assert original["routing"] == "Greedy"
    assert original["channel_backend"] == "online"
    assert original["channel_choices"] == [1, 6, 11]
    assert cfg["routing"] == "dsdv"
    assert cfg["channel_backend"] == "uavnetsim_a2a"
    assert cfg["source_multichannel"] is True
    assert cfg["channels"] == [1, 6, 11]
    assert cfg["CCA_dbm"] == -82.
    assert cfg["SINR_threshold_db"] == 6.
    assert cfg["Warp_PHY_ack_concurrent_limit_per_radio"] == 8
    assert cfg["source_PHY_ack_concurrent_limit"] is None
    assert cfg["num_uavs"] == 6 and cfg["num_buildings"] == 10 and cfg["num_blackouts"] == 3
    assert cfg["GCS_logical_xyz_m"] == [0.,0.,0.]
    assert cfg["GCS_RF_antenna_ablation_xyz_m"] == [0.,0.,1.5]
    assert cfg["mission_hello_airtime_us"] == 440
    assert cfg["source_hello_airtime_us"] == 360
    assert cfg["extra_hello_telemetry_bytes"] == 20
    assert cfg["project_DS_application_header_bytes"] == 12
    assert cfg["project_DS_record_bytes"] == 8
    assert cfg["project_DS_entries_per_packet_max"] == 62
    assert cfg["source_rng_mt19937_bit_exact"] is False
    assert cfg["total_SimPy_Warp_behavior_proven"] is False
    assert cfg["20k_episode_convergence_proven"] is False


def test_no_replace_when_original_80211b_dsdv_csma_a2a_are_available():
    data = audit()
    rows = {r["component"]:r for r in data["source_policy"]}
    assert len(rows) == len(data["source_policy"]) >= 12
    source_parts = ("Channel PHY", "802.11b channel", "CSMA/CA", "DSDV", "A2A")
    for prefix in source_parts:
        matched = [r for name,r in rows.items() if name.startswith(prefix)]
        assert len(matched) == 1,prefix
        assert matched[0]["available_in_pinned_original"] is True
        assert matched[0]["treatment"] == "PORT_SOURCE_TO_WARP"
        assert matched[0]["original_source_file"] is not None
        assert matched[0]["unresolved"]  # do not claim universal equivalence
    for prefix in ("Static GCS", "Deterministic no-network", "Dempster-Shafer"):
        matched = [r for name,r in rows.items() if name.startswith(prefix)]
        assert len(matched) == 1,prefix
        assert matched[0]["available_in_pinned_original"] is False
        assert matched[0]["treatment"].startswith("EXTEND_")
        assert matched[0]["why"]


def test_cannot_confuse_source_hop_ack_with_ds_end_to_end_ack():
    rows={r["component"]:r for r in audit()["source_policy"]}
    rec=rows["Hop ACK versus DS application E2E ACK"]
    assert rec["available_in_pinned_original"] is True
    assert rec["treatment"] == "SOURCE_HOP_ACK_PLUS_PROJECT_E2E_EXTENSION"
    assert "per-hop" in rec["why"]
    assert "accepted/updated" in rec["source_vs_project_boundary"]
    assert "E2E" in rec["unresolved"]
