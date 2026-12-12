"""A shared actor averages optimized objectives, not zero dead-agent losses."""
import pytest
import torch
from tests.test_v60_algorithm_smoke import _config,_batch
from uav_network.algorithms.masac import learner

@pytest.mark.parametrize('alive_agents',[1,3,6])
def test_shared_actor_loss_and_adam_moments_use_only_eligible_agents(monkeypatch,alive_agents):
    torch.set_num_threads(1);torch.manual_seed(44)
    c=_config('masac');c.masac.share_actor_parameters=True;c.masac.grad_clip_norm=0.
    m=learner.MASAC(c,21,126);b=_batch();b['observation'][:,alive_agents:,9]=0
    with torch.no_grad():
        for p in m.critics.parameters():p.zero_()
    ac=m.log_alpha_continuous.detach().exp().clone();ad=m.log_alpha_discrete.detach().exp().clone()
    seen={};sample=m._sample_agents
    def capture(*args,**kw):
        out=sample(*args,**kw);seen['sample']=out
        return out
    m._sample_agents=capture
    original_step=learner.step_actor_optimizers
    def observe(losses,optimizers,parameters,*args,**kw):
        cont,logs,probs,log_probs=seen['sample']
        expected=(ac[None,:]*logs+ad[None,:]*(probs*log_probs).sum(-1))[:,:alive_agents].mean()
        seen['expected']=float(expected.detach());seen['optimized']=float(losses[0].detach())
        seen['grad']=torch.autograd.grad(expected,list(m.actors[0].parameters()),retain_graph=True)
        return original_step(losses,optimizers,parameters,*args,**kw)
    monkeypatch.setattr(learner,'step_actor_optimizers',observe)
    out=m.update_actor(b)
    assert seen['optimized']==pytest.approx(seen['expected'],abs=1e-6)
    assert out['actor_loss']==pytest.approx(seen['expected'],abs=1e-6)
    for p,g in zip(m.actors[0].parameters(),seen['grad']):
        torch.testing.assert_close(m.actor_optimizers[0].state[p]['exp_avg'],.1*g,rtol=2e-5,atol=2e-7)
