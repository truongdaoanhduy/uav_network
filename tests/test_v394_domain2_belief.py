"""Domain 2 CPU pure function red/green tests for uncertain DS, Xue, utility contracts."""
import numpy as np
import pytest


def test_d2_13_provenance_sentinel_eta_and_one_false_alarm_cap():
    from zhang_xue.belief.dempster_shafer import (fuse_provenance_counts,
        fuse_ewma_provenance_uq88, sensor_likelihood_to_bba, decode_uq88)
    assert fuse_provenance_counts([20,1],[0,0],[-1,3],[0,0],eta=0.,mode='zhang_max')[0]==pytest.approx(.8)
    with pytest.raises(ValueError):fuse_provenance_counts([1],[0],[1],[1],eta=-.01)
    with pytest.raises(ValueError):fuse_ewma_provenance_uq88([256],[0],[1],4,eta=-.01)
    with pytest.raises(ValueError):decode_uq88(True)
    with pytest.raises(ValueError):decode_uq88(65536)
    assert sensor_likelihood_to_bba(.85,.03)==pytest.approx((.8,.8))


def test_d2_13_xue_upload_discount_max_and_sum():
    from zhang_xue.belief.dempster_shafer import fuse_provenance_counts
    kwargs=dict(n_pos=[1,0],n_neg=[0,0],gen_ts_s=[1,-1],rx_age_s=[np.log(2)/.02,0],eta=.02)
    assert fuse_provenance_counts(**kwargs,mode='zhang_max')[0]==pytest.approx(.4,abs=1e-5)
    assert fuse_provenance_counts(**kwargs,mode='sum')[0]==pytest.approx(.4,abs=1e-5)


def test_d2_14_no_default_cap_stable_belief_and_invalid_counts():
    from zhang_xue.gpu.v149_ds_reference import StableDSOptions,ds_counts_stable
    assert StableDSOptions().n_eff_cap is None
    f,e,u,*_=ds_counts_stable(np.array([30.]),np.array([25.]))
    assert float(f[0])==pytest.approx(.99968,abs=1e-5)
    x=ds_counts_stable(30.,25.,cfg=StableDSOptions(n_eff_cap=50,r_pos=1-1e-7,r_neg=1-1e-7))
    assert all(np.all(np.isfinite(v)) for v in x[:4])
    with pytest.raises(ValueError):ds_counts_stable(np.nan,1.)
    with pytest.raises(ValueError):ds_counts_stable(-1.,1.)


def test_d2_17_correlation_default_max_cooldown_and_negative_evidence():
    from zhang_xue.belief.ds_correlation_mitigation import DSCorrelationMitigator
    x=DSCorrelationMitigator(num_uavs=2,num_cells=3,mode='raw_iid',cooldown_s=5)
    assert x.fusion_mode=='zhang_max'
    for t in range(11):x.record(0,0,True,t)
    assert int(x.indep_pos_hits[0])==3
    x.record(1,0,True,0)
    assert x.fused_cell(0)[0]<.99999999  # MAX rather than sum
    y=DSCorrelationMitigator(num_uavs=2,num_cells=3,mode='raw_iid')
    y.record(0,0,True,0)
    assert int(y.uav_pos_mask[0])==1
    y.record(0,0,False,1);y.record(0,0,False,2)
    assert int(y.uav_pos_mask[0])==0


def test_d2_21_cpu_validation_rejects_boolean_and_invalid_index():
    from zhang_xue.environment.aoi_metrics import fixed_horizon_aoi_no_new_deliveries
    from zhang_xue.environment.coverage_metrics import observed_coverage_stats
    from zhang_xue.sensing.keyed_rng import sensor_uniform
    from zhang_xue.sensing.gimbal_cone import slew_azimuth
    with pytest.raises(ValueError):fixed_horizon_aoi_no_new_deliveries(observed_sum_cell_seconds=0.,current_mean_cell_age_s=0.,t=True,horizon=10,num_cells=5)
    with pytest.raises(ValueError):observed_coverage_stats(np.full((2,2,3),-1),np.full(3,-1),np.arange(2),[-1])
    with pytest.raises(ValueError):observed_coverage_stats(np.full((2,2,3),-1),np.full(3,-1),np.arange(2),[1,1])
    with pytest.raises(ValueError):sensor_uniform(44,1<<32,1,1,1)
    with pytest.raises(ValueError):slew_azimuth(np.array([0.]),np.array([1.]),True)
    assert fixed_horizon_aoi_no_new_deliveries(observed_sum_cell_seconds=0.,current_mean_cell_age_s=0.,t=1,horizon=3,num_cells=1,dt_s=.5)==pytest.approx(.5)
