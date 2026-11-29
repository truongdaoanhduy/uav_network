"""Real Warp-v67 packet trace evidence: capture opt-in, source-index reversal, TTL isolation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import pytest

BASE=Path(__file__).resolve().parents[1]
FIX=BASE/"tests/fixtures/v165_capture_cpu"
OLD=BASE/"tests/fixtures/v163_warp_cpu"
PROBE=BASE/"scripts/gpu/v165_capture_ablation_actual_warp_probe.py"
TRACKED={"OFF","ON","SWAP_OFF","SWAP_ON","EQUAL_ON","SINGLE_OFF","SINGLE_ON","ACK_ON"}


def event_at(d,t):
    e=[x for x in d["timeline"] if x["time_us"]==t]
    assert len(e)==1,(t,len(e))
    return e[0]


def read(name):
    return json.loads((FIX/f"{name}.json").read_text())


def ack_starts(d,at=None):
    return [e["time_us"] for e in d["tx_start_events"] if e["state"]=="TX_ACK"
            and (at is None or e["time_us"]==at)]


def test_real_cpu_weak_first_default_no_capture_initial_collision():
    old=read("OFF")
    assert old["enable_strongest_capture"] is False
    assert event_at(old,382)["stats"]["stats_gcs"]==0
    assert not ack_starts(old,392)
    assert [x["radio"] for x in old["tx_start_events"] if x["time_us"]==70]==[0,1]


def test_real_cpu_optin_strong_capture_at_original_simpy_ack_time():
    on=read("ON")
    assert on["enable_strongest_capture"] is True
    assert event_at(on,382)["stats"]["stats_gcs"]==1
    assert ack_starts(on,392)==[392]
    assert event_at(on,512)["stats"]["stats_mac_ack"]==1


def test_real_cpu_reversed_source_order_capture_is_consistent():
    off=read("SWAP_OFF")
    on=read("SWAP_ON")
    assert off["swap_senders"] and on["swap_senders"]
    assert event_at(off,382)["stats"]["stats_gcs"]==1
    assert event_at(on,382)["stats"]["stats_gcs"]==1
    assert ack_starts(off,392)==ack_starts(on,392)==[392]


def test_real_cpu_equal_power_collision_does_not_get_false_capture():
    on=read("EQUAL_ON")
    assert on["equal_power"] and on["enable_strongest_capture"]
    assert event_at(on,382)["stats"]["stats_gcs"]==0
    assert not ack_starts(on,392)


def test_real_cpu_without_collision_identical_with_capture_toggle():
    a,b=read("SINGLE_OFF"),read("SINGLE_ON")
    assert a["timeline"]==b["timeline"]
    assert a["tx_start_events"]==b["tx_start_events"]
    assert a["ending_stats"]==b["ending_stats"]
    assert ack_starts(a,372)==[372]


def test_real_cpu_ack_loss_does_not_modify_hop_ttl_or_ack_outage():
    on=read("ACK_ON")
    assert on["ending_stats"]["stats_mac_ack"]==0
    assert on["ending_stats"]["stats_retry"]==5
    assert on["ending_stats"]["stats_drop"]==1
    assert on["ending_stats"]["stats_ttl"]==0


@pytest.mark.parametrize("name,original",[("SINGLE_OFF","single_312"),("OFF","collision_312")])
def test_capture_default_off_real_warp_traces_equal_original_v163(name,original):
    a=read(name)
    ref=json.loads((OLD/f"{original}.json").read_text())
    for k in ("timeline","tx_start_events","ending_stats","gpu_backoff_rng_initial_seeds"):
        assert a[k]==ref[k],(name,k)


def test_old_original_v163_probe_live_runs_on_capture_modified_kernel_with_flag_implicitly_off(tmp_path):
    """Not only replay fixture: launch the pre-existing V163 probe against the V165 kernel."""
    pytest.importorskip("warp", reason="Requires NVIDIA Warp to run live GPU/CPU probe")
    proc=subprocess.run([sys.executable,
        str(BASE/"scripts/gpu/v163_warp_gpu_packet_event_probe.py"),
        "--device","cpu","--case","collision_312","--cw-mode","upstream",
        "--output",str(tmp_path/"legacy.json")],cwd=BASE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=90)
    assert proc.returncode==0,(proc.stdout[-900:],proc.stderr[-900:])
    current=json.loads((tmp_path/"legacy.json").read_text())
    expected=json.loads((OLD/"collision_312.json").read_text())
    assert current==expected


def test_capture_knob_propagates_through_actual_GPUWorldV80Params_parser_and_mission():
    pytest.importorskip("warp", reason="Requires NVIDIA Warp to construct WarpParallelMissionV80")
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    frozen=BASE/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"
    params=GPUWorldV80Params.from_yaml(frozen,envs=1,device="cpu",seed=44,
                                       enable_strongest_capture=True)
    assert params.enable_strongest_capture is True
    env=WarpParallelMissionV80(params)
    assert env.network.dims.enable_strongest_capture==1
    assert env.params.enable_strongest_capture is True
    assert env.buffers["obs"].shape[-1]==549  # V157 obs schema remains unchanged
