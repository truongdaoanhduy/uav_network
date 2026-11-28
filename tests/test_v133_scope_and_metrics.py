"""V133 independent regression for the true metric contract and G05 claim limits."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
def _load(path):
 spec=importlib.util.spec_from_file_location(path.stem,path)
 mod=importlib.util.module_from_spec(spec)
 assert spec.loader
 spec.loader.exec_module(mod)
 return mod

def test_true_num_targets_rejected_by_validation_not_signature():
 m=_load(ROOT/'scripts/gpu/v131_delivery_metric_contract.py')
 with pytest.raises(ValueError, match='num_targets must be'):
  m.delivery_percentages(1,1,num_targets=True)
 with pytest.raises(ValueError, match='num_targets must be'):
  m.delivery_percentages(1,1,num_targets=False)

def test_correct_current_vs_historical_delivery():
 m=_load(ROOT/'scripts/gpu/v131_delivery_metric_contract.py')
 active,ever=m.delivery_percentages(np.array([14,15]),np.array([15,15]),num_targets=15)
 np.testing.assert_allclose(active,[14/15*100,100])
 np.testing.assert_allclose(ever,[100,100])

def test_invalid_c111_monotonicity_rejected():
 m=_load(ROOT/'scripts/gpu/v131_delivery_metric_contract.py')
 with pytest.raises(ValueError): m.delivery_percentages(15,14,num_targets=15)
 with pytest.raises(ValueError): m.delivery_percentages(np.nan,1,num_targets=15)

def test_g05_probe_describes_actual_scope_not_100pct_parity():
 m=_load(ROOT/'scripts/gpu/v132_g05_zero_rng_parity_probe.py')
 assert m.DET_PF>0 and m.DET_PD<1
 s=(ROOT/'scripts/gpu/v132_g05_zero_rng_parity_probe.py').read_text()
 assert '"UavNetSim_SimPy_event_parity_verified": False' in s
 assert '"full_world_all_observations_parity_verified": False' in s
 assert 'tier_c_gcs_tp_exact_match' in s
