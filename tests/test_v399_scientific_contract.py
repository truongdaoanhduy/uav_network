"""The declared V395 production profile rejects silent physical drift."""
from dataclasses import replace
from pathlib import Path
import pytest
import yaml
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu import v395_active_config_contract as contract


@pytest.mark.parametrize('key,value', [
    ('swept_penalty_optin', False), ('energy_full_step_preflight', False),
    ('zhang_reward_no_shield', False), ('zhang_force_action', False),
    ('v_max_mps', 35.0), ('a_max_mps2', 7.0),
    ('uav_safe_distance_m', 40.0), ('e_max_j', 200000.0),
])
def test_production_contract_rejects_physical_parameter_drift(key, value):
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    with pytest.raises(ValueError, match=key):
        contract.validate_v395_neighbor82_contract(replace(w.params, **{key: value}))


def test_contract_rejects_unknown_frozen_source_file(tmp_path, monkeypatch):
    cfg = yaml.safe_load(contract._PATH.read_text())
    cfg['source_v336_locked'] = 'different_source.yaml'
    file = tmp_path / 'contract.yaml'
    file.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(contract, '_PATH', file)
    with pytest.raises(ValueError, match='source'):
        contract.load_v395_neighbor82_contract()
