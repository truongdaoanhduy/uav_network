"""D1-C04: strict new Neighbor82 JSON profiles, legacy schema frozen."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.gpu.train_one_hop_power_v365 import load_pilot_config_v365
from scripts.gpu.train_localobs_v376 import parse_v376_localobs_config, run_single_v376

ROOT=Path(__file__).resolve().parents[1]
FILES=['v380_neighbor82_learned_actor90.json',
       'v380_neighbor82_fixed_hello_actor89.json',
       'v380_neighbor82_fixed_both_actor88.json']


@pytest.mark.parametrize('file',FILES)
def test_v380_neighbor82_schema_is_strict_and_complete(file):
    config=load_pilot_config_v365(ROOT/'configs'/file)
    assert config['hello_frame_bytes']==82
    assert config['neighbor82_v377'] is True
    assert config['actor_obs_mode']=='compact90'
    assert config['learning_starts_transitions']==4
    assert 'learning_starts' not in config


@pytest.mark.parametrize('field,bad',[
    ('routing_control_plane','dsdv_hello_neighbors_and_reverse_ack'),
    ('hello_frame_bytes',110), ('neighbor82_v377',False),
    ('actor_obs_mode','nopeer60'), ('max_learned_power_w',0.5),
    ('ack_power_w',0.5),('gcs_hello_power_w',0.5),
    ('power_max_w',0.1),('hello_interval_seconds',1.0),
    ('learning_starts_transitions',True),
    ('enabled',False), ('prune_fixed_power_obs_v376',True),
    ('totally_unknown_key',1),
])
def test_reject_invalid_neighbor82_config_before_world(tmp_path,field,bad):
    raw=json.loads((ROOT/'configs'/FILES[0]).read_text())
    raw[field]=bad
    path=tmp_path/'bad.json';path.write_text(json.dumps(raw))
    with pytest.raises((ValueError,TypeError)):
        load_pilot_config_v365(path)


@pytest.mark.parametrize('file,dim',list(zip(FILES,(90,89,88))))
def test_json_only_cli_executes_neighbor82_and_actor_dimension(tmp_path,file,dim):
    output=tmp_path/'metrics.json'
    cp=subprocess.run([sys.executable,'scripts/gpu/train_one_hop_power_v365.py',
                       '--config',str(ROOT/'configs'/file),'--output',str(output)],
                      cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert cp.returncode==0,cp.stderr[-1800:]
    result=json.loads(output.read_text())
    assert result['neighbor82_v377'] is True
    assert result['hello_frame_bytes']==82
    assert result['actor_obs_dim']==dim
    assert result['effective_config']['world_params_effective']['routing_profile']=='neighbor82'
    assert result['effective_config']['run_settings']['learning_starts_unit']=='transitions'


def test_v376_strict_v380_neighbor82_support(tmp_path):
    old=json.loads((ROOT/'configs/v376_hello110_fixed_actor88.json').read_text())
    old.update(schema='V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1',
               hello_frame_bytes=82,actor_obs_mode='compact90',
               actor_obs_dim=88,neighbor82_v377=True)
    p=tmp_path/'v380.json';p.write_text(json.dumps(old))
    parsed=parse_v376_localobs_config(p)
    assert parsed['neighbor82_v377'] is True
    assert parsed['actor_obs_dim']==88


def test_v376_standalone_neighbor82_mode_runs_with_actual_world(tmp_path):
    old=json.loads((ROOT/'configs/v376_hello110_fixed_actor88.json').read_text())
    old.update(schema='V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1',
               hello_frame_bytes=82,actor_obs_mode='compact90',
               actor_obs_dim=88,neighbor82_v377=True,
               envs=2,steps=8,batch_size=4,learning_starts=2)
    p=tmp_path/'v380.json';p.write_text(json.dumps(old))
    parsed=parse_v376_localobs_config(p)
    result=run_single_v376(parsed)
    assert result['neighbor82_v377'] is True
    assert result['actor_obs_dim']==88
    assert result['training_updates']==6
