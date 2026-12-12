"""SILENT is a recipient, and exhausted radios use the minimum RF coordinate."""
import pytest
import torch
from uav_network.algorithms.core.action_utils import canonical_continuous

@pytest.mark.parametrize('dest',[0,1])
def test_alive_silent_keeps_selected_power_and_dead_maps_to_minimum(dest):
    obs=torch.zeros(2,21);obs[0,9]=1.
    cont=torch.tensor([[.2,-.3,.75],[.2,-.3,.75]],requires_grad=True)
    out=canonical_continuous(cont,obs,torch.full((2,),dest),learn_power=True)
    torch.testing.assert_close(out[0],cont[0])
    torch.testing.assert_close(out[1],torch.tensor([0.,0.,-1.]))
    out.sum().backward();torch.testing.assert_close(cont.grad[1],torch.zeros(3))

def test_masac_counterfactual_rf_matches_executed_dead_rf():
    from tests.test_v60_algorithm_smoke import _config
    from uav_network.algorithms.masac.learner import MASAC
    c=_config('masac');c.network.power_control='learned';m=MASAC(c,21,126)
    obs=torch.zeros(2,21);obs[:,-7:]=1.
    raw,logp,probs,logs=m._sample(m.actors[0],obs)
    assert (raw[:,:2]==0.).all() and (raw[:,2]==-1.).all()
    assert (logp==0.).all() and (probs[:,0]==1.).all()
