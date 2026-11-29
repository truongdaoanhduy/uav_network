"""V168 N007: avoid seed alias due to signed 32-bit Warp kernel casts; RF dB overflow."""
from __future__ import annotations
import pytest
from pathlib import Path
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
YAML=Path(__file__).resolve().parents[1]/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml"

@pytest.mark.parametrize('seed',[2**31,2**32,2**32+1,2**63])
def test_reject_seeds_outside_signed_int32_range(seed):
    with pytest.raises(ValueError,match="seed"):
        GPUWorldV80Params.from_yaml(YAML,envs=1,device="cpu",seed=seed)

@pytest.mark.parametrize('key,value',[
    ("cca_threshold_dbm",1e308),
    ("snr_threshold_db",1e308),
    ("cca_threshold_dbm",-1e308),
    ("snr_threshold_db",-1e308),
])
def test_reject_finite_db_values_that_cannot_be_represented_as_positive_normal_f32(key,value):
    with pytest.raises(ValueError,match=key):
        GPUWorldV80Params.from_yaml(YAML,envs=1,device="cpu",seed=44,**{key:value})

@pytest.mark.parametrize('seed',[0,1,44,2**31-1])
def test_accept_int32_safe_seed(seed):
    p=GPUWorldV80Params.from_yaml(YAML,envs=1,device="cpu",seed=seed)
    assert p.seed==seed

@pytest.mark.parametrize("cca,snr",[(-82.0,6.0),(-100.0,-3.0),(-150.0,12.0)])
def test_accept_representable_rf_decibel_thresholds(cca,snr):
    p=GPUWorldV80Params.from_yaml(YAML,envs=1,device="cpu",seed=44,cca_threshold_dbm=cca,snr_threshold_db=snr)
    assert p.cca_threshold_dbm==cca and p.snr_threshold_db==snr
