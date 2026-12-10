import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac import learner

@pytest.mark.parametrize('shared',[False,True])
def test_every_team_critic_uses_all_agents_entropy(monkeypatch,shared):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.masac.share_critic_parameters=shared
    m=learner.MASAC(c,21,126)
    with torch.no_grad():
        for p in m.target_critics.parameters():p.zero_()
    sampled={};actual=[]
    original_sample=m._joint_sample
    def sample(*a,**kw):
        out=original_sample(*a,**kw);sampled['value']=out
        return out
    m._joint_sample=sample
    bellman=learner.soft_bellman_target
    def capture(reward,term,soft,gamma):
        actual.append(soft.detach().clone())
        return bellman(reward,term,soft,gamma)
    monkeypatch.setattr(learner,'soft_bellman_target',capture)
    m.update_critic(_batch())
    joint,logs,probs,log_probs,continuous=sampled['value']
    entropy=-(m.log_alpha_discrete.exp()[None,:]*(probs*log_probs).sum(-1)
              +m.log_alpha_continuous.exp()[None,:]*logs).sum(-1)
    assert len(actual)==(1 if shared else 6)
    for v in actual:torch.testing.assert_close(v,entropy,rtol=1e-5,atol=1e-5)
