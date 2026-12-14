"""Production geometry and evaluation horizon must reject silent contract drift."""
from dataclasses import replace
import pytest
from scripts.gpu.v395_active_config_contract import validate_v395_neighbor82_contract
from tests.test_v418_verified_adapter_reset import adapter
from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized

@pytest.mark.parametrize('height',[75.,100.,111.])
def test_canonical_contract_rejects_an_unlocked_roof_height(height):
    env=adapter('cpu')
    assert env.world.params.rect_building_height_m==110.
    with pytest.raises(ValueError,match='rect_building_height_m'):
        validate_v395_neighbor82_contract(replace(env.world.params,rect_building_height_m=height))

def test_evaluation_rejects_short_horizon_before_resetting_state():
    class Env:
        horizon=10
        def reset(self,**kwargs):
            raise AssertionError('Invalid evaluation mutated environment before validation')
    with pytest.raises(ValueError,match='horizon'):
        evaluate_vectorized(None,Env(),9)
