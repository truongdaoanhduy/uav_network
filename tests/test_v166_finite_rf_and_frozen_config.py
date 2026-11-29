"""V166: RF thresholds must reject nonfinite values before Warp compilation."""
from pathlib import Path
import math
import pytest
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

YAML=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'

@pytest.mark.parametrize('name,value',[
    ('cca_threshold_dbm',float('nan')),
    ('cca_threshold_dbm',float('inf')),
    ('cca_threshold_dbm',-float('inf')),
    ('snr_threshold_db',float('nan')),
    ('snr_threshold_db',float('inf')),
    ('snr_threshold_db',-float('inf')),
])
def test_nonfinite_rf_threshold_fails_before_warp(name,value):
    with pytest.raises(ValueError,match=name):
        GPUWorldV80Params.from_yaml(YAML,envs=1,device='cpu',seed=44,**{name:value})

@pytest.mark.parametrize('value',[None,0,1,'false',float('nan')])
def test_braking_strict_flag_is_real_boolean(value):
    with pytest.raises(ValueError,match='strict_braking_terminate'):
        GPUWorldV80Params.from_yaml(YAML,envs=1,device='cpu',seed=44,strict_braking_terminate=value)

@pytest.mark.parametrize('cca,snr',[(-82.0,6.0),(-100.0,-3.0)])
def test_finite_realistic_rf_threshold_remains_supported(cca,snr):
    p=GPUWorldV80Params.from_yaml(YAML,envs=1,device='cpu',seed=44,cca_threshold_dbm=cca,snr_threshold_db=snr)
    assert p.cca_threshold_dbm==cca and p.snr_threshold_db==snr

def test_frozen_yaml_no_implicit_capture():
    p=GPUWorldV80Params.from_yaml(YAML,envs=1,device='cpu',seed=44)
    assert not p.enable_strongest_capture
    assert p.horizon==1000 and p.v_max_mps==15.0
    assert p.uav_safe_distance_m==50.0 and p.enable_peer is False
