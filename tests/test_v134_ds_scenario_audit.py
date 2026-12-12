"""V134 scenario DS-only negative gates and paper-calibration exposure.

No canonical algorithm or V133 active scenario YAML is modified.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"research/zhang_xue/configs"
from zhang_xue.configuration.loader import load_scenario
from zhang_xue.environment.configuration import EnvConfigV54
from zhang_xue.belief.dempster_shafer import (
    counts_to_canonical_ds_stable,fuse_raw_provenance_counts,
    sensor_likelihood_to_bba,
)
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params

@pytest.mark.parametrize("filename",[
    "scenario_v103_ds_only_1km.yaml",
    "scenario_v105_ds_rf_stress_1km.yaml",
])
def test_active_belief_estimator_is_DS_and_motion_only(filename):
    c=load_scenario(CONFIG/filename)
    assert c.belief_inference_mode=="dempster_shafer"
    assert c.static_evidence_mode=="raw_u16_count"
    assert c.ds_aoi_eta==0.0
    assert c.ds_fusion_mode=="sum"
    assert c.exploration_reward_mode=="first_visit"
    assert c.obs_schema_v2
    assert c.safety_horizon_s==900
    assert c.num_uavs==6 and c.grid_w==20 and c.num_targets==15
    assert c.map_size_m==1000.0 and c.uav_alt_m==50.0
    assert c.tx_power_w==pytest.approx(0.1)
    assert not c.enable_tx_power_control
    assert c.comm_action_mode=="compact_3"
    p=GPUWorldV80Params.from_yaml(CONFIG/filename,envs=2,device="cpu",seed=44)
    assert p.tx_power_w==pytest.approx(0.1)
    assert p.horizon==900

@pytest.mark.parametrize("filename",[
    "scenario_v103_ds_only_1km.yaml",
    "scenario_v105_ds_rf_stress_1km.yaml",
])
def test_bayesian_backend_rejected_from_live_CPU_and_GPU_configuration(filename):
    with pytest.raises(ValueError,match="belief_inference_mode"):
        load_scenario(CONFIG/filename,("belief_inference_mode=bayesian_logodds",))
    with pytest.raises(ValueError,match="belief_inference_mode"):
        EnvConfigV54(belief_inference_mode="bayesian_logodds",
                     static_evidence_mode="raw_u16_count",ds_aoi_eta=0.0)

def test_retired_bayesian_Warp_kernel_fail_closed_instead_of_being_imported():
    with pytest.raises(ImportError,match="retired"):
        importlib.import_module("zhang_xue.gpu.kernels.mission_v91_bayesian")

def test_DS_vacuous_and_first_passage_numeric_from_actual_equation():
    assert fuse_raw_provenance_counts([0]*6,[0]*6,[-1]*6)==(0.0,0.0,1.0)
    first=counts_to_canonical_ds_stable(1,0,0.8,0.8)
    second=counts_to_canonical_ds_stable(2,0,0.8,0.8)
    assert first[0]==pytest.approx(.8)
    assert first[2]==pytest.approx(.2)
    assert second[0]==pytest.approx(.96)
    assert second[2]==pytest.approx(.04)
    assert first[0]<.90 and second[0]>=.90 and second[2]<.20

def test_two_sensor_parameters_are_not_identical_to_likelihood_mass_mapping():
    mf,me=sensor_likelihood_to_bba(.85,.03,max_mass=None)
    assert mf==pytest.approx(1-.03/.85)
    assert me==pytest.approx(1-.15/.97)
    assert mf > .80 and me > .80  # Config mass=.8 is capped/design assumption
    assert sensor_likelihood_to_bba(.85,.03)==pytest.approx((.80,.80))

def test_temporally_correlated_false_positive_risk_is_a_science_gate_not_a_code_fix():
    pf=.03
    independent_two_fp=pf*pf
    fully_dependent_two_fp=pf
    assert fully_dependent_two_fp/independent_two_fp==pytest.approx(1/pf)
    assert fully_dependent_two_fp==pytest.approx(.03)
    assert independent_two_fp==pytest.approx(.0009)

def test_v103_vs_v105_factorial_is_confound_only_in_no_controlled_ablation():
    c1=load_scenario(CONFIG/"scenario_v103_ds_only_1km.yaml")
    c2=load_scenario(CONFIG/"scenario_v105_ds_rf_stress_1km.yaml")
    assert c1.mac_noise_power_w != c2.mac_noise_power_w
    assert c1.enable_peer_dissemination != c2.enable_peer_dissemination
    assert c1.enable_data_mule_forwarding != c2.enable_data_mule_forwarding
    assert c1.tx_power_w==c2.tx_power_w==.1
    assert c1.rf_per_building_loss_db==c2.rf_per_building_loss_db==12.0
    assert c1.belief_inference_mode==c2.belief_inference_mode=="dempster_shafer"
