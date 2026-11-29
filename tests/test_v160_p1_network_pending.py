"""Stop-and-wait E2E ACK producer parity for CPU vs Warp pending destination gating."""
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
SC=ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

def new_dirty_net():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    from dataclasses import replace
    e=ZhangXue7NodePacketEnv(replace(load_scenario(SC),cpu_stop_and_wait_pending_gate=True));e.reset(seed=44)
    n=e.net
    n.ledger_gen_ts_s[0,0,55]=1
    n.ledger_pos[0,0,55]=256
    return e,n

def test_live_pending_e2e_suppresses_cpu_local_dirty_preview_and_mask():
    env,n=new_dirty_net()
    assert n.count_all_dirty_entries_non_oracle(0,6)==1
    original=n.get_dirty_entries_non_oracle(0,6)
    assert len(original)==1
    assert n.enqueue_app_data(0,6,original) is not None
    assert len(n.e2e_pending)==1
    assert n.count_all_dirty_entries_non_oracle(0,6)==0
    assert n.get_dirty_entries_non_oracle(0,6)==[]
    _,_,mask=env._build_obs_state_mask()
    assert mask[0,1]==0

def test_pending_expiry_recovers_cpu_send_opportunity():
    env,n=new_dirty_net()
    first=n.get_dirty_entries_non_oracle(0,6)
    n.enqueue_app_data(0,6,first)
    for key in list(n.e2e_pending_expires_us):
        n.e2e_pending_expires_us[key]=n.sim_time_us
    assert n.count_all_dirty_entries_non_oracle(0,6)==1
    assert n.get_dirty_entries_non_oracle(0,6)==first

def test_other_destination_not_blocked_by_pending_gcs_when_peer_enabled():
    env,n=new_dirty_net()
    n.enqueue_app_data(0,6,n.get_dirty_entries_non_oracle(0,6))
    assert n.count_all_dirty_entries_non_oracle(0,1)==1

def test_warp_existing_pending_mask_semantics():
    p=ROOT/"research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py"
    src=p.read_text()
    assert "s.pending_valid[e, u, p_idx]" in src
    assert "s.pending_expiry[e, u, p_idx] > s.now[e]" in src
    assert "s.dirty_dest[e, u, dst] = wp.uint8(0)" in src


def test_default_cpu_v157_keeps_multi_pending_legacy_semantics():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.environment.core import ZhangXue7NodePacketEnv
    env=ZhangXue7NodePacketEnv(load_scenario(SC));env.reset(seed=44)
    n=env.net
    assert n.cpu_stop_and_wait_pending_gate is False
    n.ledger_gen_ts_s[0,0,55]=1
    n.ledger_pos[0,0,55]=256
    entries=n.get_dirty_entries_non_oracle(0,6)
    assert entries
    assert n.enqueue_app_data(0,6,entries) is not None
    assert n.count_all_dirty_entries_non_oracle(0,6)==1
    assert n.get_dirty_entries_non_oracle(0,6)==entries
