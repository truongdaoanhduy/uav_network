"""V374 controlled RF=100mW vs500mW experiment integrity checks."""
from __future__ import annotations
import pytest
from scripts.gpu.compare_rf_controlled_v374 import simulate_case,compare
from scripts.gpu.compare_rf_mac_stress_v374 import packet_pair

@pytest.mark.parametrize("frame_bytes",[90,110])
@pytest.mark.parametrize("motion",["orbit","radial"])
def test_same_motion_exact_trace_and_identical_gcs_requests(frame_bytes,motion):
    kw=dict(seed=44,frame_bytes=frame_bytes,steps=20,
            selection="gcs_only",motion=motion)
    a=simulate_case(power_w=.1,**kw)
    b=simulate_case(power_w=.5,**kw)
    assert a["position_sha256"]==b["position_sha256"]
    assert a["command_sha256"]==b["command_sha256"]
    assert a["requested_schedule"]==b["requested_schedule"]==120
    assert a["uav_meters_traveled"]>0
    assert b["uav_battery_j"]>a["uav_battery_j"]
    assert a["stop_reason"]==b["stop_reason"]=="completed_requested_steps"
    assert min(a["gcs_channel_nonzero_pair_steps"],b["gcs_channel_nonzero_pair_steps"])>=0
    for result in (a,b):
        assert result["sampled_radio_observations"]==7*result["steps_executed"]
        assert 0<=result["sampled_radio_backoff_or_frozen"]<=result["sampled_radio_observations"]

@pytest.mark.parametrize("scenario",[
    "strong_overlapping","cca_transition","hidden_terminals",
    "nlos_100m_weak","nlos_120m_weak","nlos_150m_weak","nlos_200m_weak"])
def test_no_mac_overflow_and_consistent_offered_packet_count(scenario):
    for p in (.1,.5):
        r=packet_pair(seed=44,p=p,scenario=scenario)
        assert r["offered_packets"]==2
        assert 0<=r["stats_gcs"]<=2
        assert r["stats_retry"]>=0
        assert r["stats_drop"]>=0
        assert r["source_direct_ack_phy_ok"]>=0
        assert r["source_direct_ack_phy_fail"]>=0

def test_weak_nlos100_new_power_reaches_real_receiver_and_ack():
    a=packet_pair(seed=44,p=.1,scenario="nlos_100m_weak")
    b=packet_pair(seed=44,p=.5,scenario="nlos_100m_weak")
    assert a["stats_gcs"]==0
    assert b["stats_gcs"]==2
    assert b["source_direct_ack_phy_ok"]>=2
    assert b["stats_retry"]<a["stats_retry"]

def test_hidden_terminals_do_not_automatically_improve_with_common_scaling():
    a=packet_pair(seed=44,p=.1,scenario="hidden_terminals")
    b=packet_pair(seed=44,p=.5,scenario="hidden_terminals")
    assert a["stats_gcs"]==b["stats_gcs"]==2
    assert a["stats_retry"]==b["stats_retry"]

def test_cca_transition_carrier_sensing_and_retry_effect():
    a=packet_pair(seed=44,p=.1,scenario="cca_transition")
    b=packet_pair(seed=44,p=.5,scenario="cca_transition")
    assert a["cca_source_received_w"]<a["cca_threshold_w"]
    assert b["cca_source_received_w"]>b["cca_threshold_w"]
    assert a["stats_gcs"]==b["stats_gcs"]==2
    assert b["stats_retry"]<a["stats_retry"]

def test_aggregate_output_reports_offered_not_raw_demand_pdr():
    result=compare(seeds=(44,),frames=(90,),steps=12,
                   selections=("gcs_only",),motion="orbit")
    assert len(result["runs"])==2
    assert result["runs"][0]["position_sha256"]==result["runs"][1]["position_sha256"]
    for x in result["runs"]:
        assert x["pdr_gcs_offered"]<=x["requested_schedule"]
        assert x["pdr_gcs_received"]<=x["pdr_gcs_offered"]
        assert x["pdr_offered_to_gcs"] is None or 0<=x["pdr_offered_to_gcs"]<=1


@pytest.mark.parametrize("distance",[150,200])
def test_far_nlos_remains_unreachable_at_both_powers(distance):
    scenario=f"nlos_{distance}m_weak"
    a=packet_pair(seed=44,p=.1,scenario=scenario)
    b=packet_pair(seed=44,p=.5,scenario=scenario)
    assert a["stats_gcs"]==b["stats_gcs"]==0
