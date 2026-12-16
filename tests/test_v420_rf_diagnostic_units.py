"""RF telemetry reports executed physical watts after cap/fixed conversion."""
import pytest
import torch
from baselines_clean.matd3_components_v414 import Neighbor82ActionAdapter
from baselines_clean.learner_diagnostics_v420 import policy_diagnostics


@pytest.mark.parametrize('cap,fixed', [(.1, (None,None,None)), (.075, (.05,None,.025))])
def test_radio_diagnostics_match_executed_physical_mapping(cap, fixed):
    raw=torch.tensor([[[0.,0.,-1.,0.,1.]]])
    alive=torch.ones((1,1),dtype=torch.bool)
    adapter=Neighbor82ActionAdapter(cont_dim=5, power_cap_w=cap, fixed_rf_power_w=fixed)
    action=adapter.apply_continuous(raw,alive)
    diagnostics=policy_diagnostics(raw,action,alive)
    for i,label in enumerate(('hello','data','ack'),2):
        expected=.025+.075*(float(action[0,0,i])+1.)/2.
        assert float(diagnostics['rf_'+label+'_power_w'])==pytest.approx(expected)
