"""The declared Neighbor82 profile validates core science before allocation."""
from dataclasses import replace
import pytest
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365,OneHopWorldV365
from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_contract

@pytest.fixture(scope='module')
def params():
    return make_one_hop_world_v365(envs=1,device='cpu',seed=44,
        neighbor82_v377=True,hello_frame_bytes=82).params

@pytest.mark.parametrize('key,value',[
    ('pd',.7),('pf',.2),('ds_mf',.7),('ds_me',.7),('confirm_th',.8),
    ('ds_uncertainty_ceiling',.7),('fov_radius_m',80.),('num_targets',14),
    ('num_buildings',9),('num_blackouts',2),('dt_s',.5),('lambda_b',1.),
    ('continuous_aoi_penalty_w',.2),('exploration_reward_mode','first_visit'),
    ('zhang_require_truth_v395',False),('gcs_x_m',20.),('gcs_y_m',20.),
    ('gcs_rf_antenna_height_m',20.),('blackout_shape_id',1),
    ('launch_radius_m',200.),('gcs_target_exclusion_m',150.),
    ('sensor_revisit_cooldown_steps',1),('zhang_padding_margin_m',100.)])
def test_core_profile_drift_rejected(params,key,value):
    with pytest.raises(ValueError,match=key):
        validate_v395_neighbor82_contract(replace(params,**{key:value}))


def test_direct_constructor_enforces_core_contract_before_initialization(params):
    with pytest.raises(ValueError,match='ds_mf'):
        OneHopWorldV365(replace(params,ds_mf=.7))
