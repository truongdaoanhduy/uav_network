"""C111 adversarial metric contract: 15 ever confirmed but only 14 currently DS-confirmed."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / 'scripts/gpu/v131_delivery_metric_contract.py'
spec=importlib.util.spec_from_file_location('v131_metric',MOD)
metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)


def test_ever_latch_100pct_must_not_masquerade_as_current_delivery_100pct():
    active,ever=metric.delivery_percentages(np.array([14,15]), np.array([15,15]), num_targets=15)
    np.testing.assert_allclose(active,[93.33333333333333,100.0])
    np.testing.assert_allclose(ever,[100.0,100.0])
    assert np.count_nonzero(active==100.0)==1
    assert np.count_nonzero(ever==100.0)==2

@pytest.mark.parametrize('a,e', [([16],[16]), ([-1],[0]), ([5],[4]), ([np.nan],[0]), ([2],[np.inf]), ([1,2],[2])])
def test_invalid_delivery_counter_shapes_and_ranges_are_rejected(a,e):
    with pytest.raises(ValueError): metric.delivery_percentages(a,e,num_targets=15)

@pytest.mark.parametrize('script', ['v98_scenario_ablation_suite.py','v96_s13_rf_ood_sweep.py','v93_mission_audit.py'])
def test_analysis_scripts_explicitly_read_active_and_historical_latches(script):
    src=(ROOT/'scripts/gpu'/script).read_text()
    assert '"gcs_tp_active"' in src
    assert 'delivery_metric_contract' in src
    assert 'current_ds_gcs_active' in src
    if script != 'v93_mission_audit.py':
        assert 'delivery_percentages(s["gcs_tp_active"], s["gcs_tp_ever"]' in src
