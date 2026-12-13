"""C-03 honest UavNetSim mode-2 semantics; B-04/E-10 explicit effective config."""
from dataclasses import replace
from pathlib import Path
import pytest
import yaml
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def _world():
    return make_one_hop_world_v365(envs=1,seed=44,device='cpu',
        neighbor82_v377=True,hello_frame_bytes=82,
        learned_ack_power_v392=True,horizon=12)


def test_c03_mode2_source_mac_not_mislabelled_single_receiver_lock_capture():
    from scripts.gpu.v311_uavnetsim_single_source import PROJECT_EXTENSIONS
    assert any('route_mode=2' in x and 'SINR' in x for x in PROJECT_EXTENSIONS)
    assert not any('single-channel receiver lock/capture, one-second' in x for x in PROJECT_EXTENSIONS)


def test_b04_e10_v395_has_distinct_effective_config_not_v336_sum_yaml():
    from scripts.gpu.v395_active_config_contract import (
        load_v395_neighbor82_contract, validate_v395_neighbor82_contract)
    cfg=load_v395_neighbor82_contract()
    assert cfg['schema']=='V395_NEIGHBOR82_3RF_EFFECTIVE_CONTRACT_V1'
    assert cfg['scientific']['ds_fusion_mode']=='zhang_max'
    assert cfg['scientific']['ds_aoi_eta']==0.0
    assert cfg['scientific']['learned_rf_max_w']==0.1
    w=_world()
    validate_v395_neighbor82_contract(w.params)
    assert w.params.zhang_max_fusion_v364 is True
    assert w.params.ds_aoi_eta==0.0
    with pytest.raises(ValueError,match='zhang_max_fusion'):
        validate_v395_neighbor82_contract(replace(w.params,zhang_max_fusion_v364=False))


def test_b04_e10_locked_v336_yaml_remains_unchanged_and_manifest_explains_diff():
    from scripts.gpu.effective_runtime_manifest_v378 import make_effective_manifest_v378
    from scripts.gpu.train_fullflow_v336 import SCENARIO,SCENARIO_SHA256
    import hashlib
    assert hashlib.sha256(Path(SCENARIO).read_bytes()).hexdigest()==SCENARIO_SHA256
    assert yaml.safe_load(Path(SCENARIO).read_text())['ds_fusion_mode']=='sum'
    w=_world()
    m=make_effective_manifest_v378(w,run_settings={'hello_frame_bytes':82},actor_obs_dim=91)
    assert m['source_yaml_matches_frozen_v336'] is True
    assert m['resolved_semantics']['ds_fusion']=='max_by_origin_counts'
    assert any(x['yaml_field']=='ds_fusion_mode' for x in m['source_yaml_values_not_equal_runtime'])
