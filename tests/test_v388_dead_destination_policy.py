import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac import learner
from uav_network.algorithms.core.action_utils import valid_destinations

@pytest.mark.parametrize('shared',[False,True])
def test_dead_agent_stale_link_mask_cannot_create_recipient_distribution(shared):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.masac.share_actor_parameters=shared
    m=learner.MASAC(c,21,126);o=torch.as_tensor(_batch()['observation']).clone()
    o[:,1,9]=0 # HELLO/link bits intentionally remain stale and valid.
    continuous,logs,probs,log_probs=m._sample_agents(o)
    assert probs[:,1,0].tolist()==[1.]*len(o)
    assert not probs[:,1,1:].any()
    assert not logs[:,1].any() and not log_probs[:,1].any()
    assert valid_destinations(o,7)[:,1].sum(-1).tolist()==[1]*len(o)
    act=m.act_batch(o,deterministic=False,return_tensors=True)
    assert not act.destination[:,1].any()


def test_shared_team_q_bootstrap_is_not_scaled_by_number_of_alive_agents(monkeypatch):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.masac.share_critic_parameters=True
    m=learner.MASAC(c,21,126);b=_batch();b['next_observation'][:,1:,9]=0
    with torch.no_grad():
        for name,p in m.target_critics.named_parameters():p.fill_(5. if name.endswith('bias') else 0.)
    sample=m._joint_sample;seen={};bellman=learner.soft_bellman_target
    def capture_sample(*a,**kw):
        out=sample(*a,**kw);seen['sample']=out
        return out
    def capture_target(reward,terminated,value,gamma):
        seen['soft']=value.clone();return bellman(reward,terminated,value,gamma)
    m._joint_sample=capture_sample;monkeypatch.setattr(learner,'soft_bellman_target',capture_target)
    m.update_critic(b)
    joint,logs,probs,log_probs,continuous=seen['sample']
    alive=torch.as_tensor(b['next_observation'][:,:,9]>.5)
    entropy=-((m.log_alpha_discrete.exp()[None,:]*(probs*log_probs).sum(-1)+m.log_alpha_continuous.exp()[None,:]*logs)*alive).sum(-1)
    torch.testing.assert_close(seen['soft'],5.+entropy,rtol=1e-5,atol=1e-5)
