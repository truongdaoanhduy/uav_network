"""Retired-agent and categorical-temperature regressions in legacy learners."""
import copy
import numpy as np
import pytest
import torch
from uav_network.algorithms.core.action_utils import canonical_continuous,joint_action
from uav_network.algorithms.matd3 import MATD3
from uav_network.algorithms.masac import MASAC
from tests.test_v60_algorithm_smoke import _config,_batch


def test_all_rf_heads_are_canonicalized_for_dead_agents_and_fixed_power():
    obs=torch.zeros(2,3,21);continuous=torch.ones(2,3,5)
    result=canonical_continuous(continuous,obs,0)
    assert torch.equal(result[...,:2],torch.zeros(2,3,2))
    assert torch.equal(result[...,2:],-torch.ones(2,3,3))
    fixed=joint_action(continuous,torch.zeros(2,3,dtype=torch.long),7,learn_power=False)
    assert torch.equal(fixed[...,2:5],torch.zeros(2,3,3))


@pytest.mark.parametrize('cls,kind',[(MATD3,'matd3'),(MASAC,'masac')])
def test_all_dead_critic_batch_does_not_advance_weights_or_optimizer(cls,kind):
    torch.manual_seed(44);m=cls(_config(kind),21,126);b=_batch();m.update_critic(b)
    before={k:v.clone() for k,v in m.state_dict().items()}
    saved=copy.deepcopy(m.critic_optimizer.state_dict());steps=m.updates
    b['observation'][:,:,9]=0
    assert m.update_critic(b)=={}
    assert m.updates==steps
    for k,v in m.state_dict().items():assert torch.equal(v,before[k]),k
    for k,values in saved['state'].items():
        for name,v in values.items():assert torch.equal(m.critic_optimizer.state_dict()['state'][k][name],v)


def test_masac_discrete_temperature_gradient_uses_only_multi_option_rows():
    torch.manual_seed(44);cfg=_config('masac');cfg.masac.mask_aware_discrete_entropy_target=True
    cfg.masac.grad_clip_norm=0
    one=MASAC(cfg,21,126);many=MASAC(cfg,21,126);many.load_state_dict(one.state_dict())
    b=_batch();b['observation'][1:,:,-7:]=0
    single={k:v[:1].copy() for k,v in b.items()}
    one.update_actor(single);many.update_actor(b)
    torch.testing.assert_close(one.log_alpha_discrete.grad,many.log_alpha_discrete.grad,rtol=2e-5,atol=2e-6)


def test_inactive_independent_masac_target_is_frozen():
    cfg=_config('masac');cfg.masac.share_critic_parameters=False
    m=MASAC(cfg,21,126);b=_batch()
    with torch.no_grad():
        for p in m.critics[2].parameters():p.add_(1.)
    before=[p.clone() for p in m.target_critics[2].parameters()]
    b['observation'][:,2,9]=0
    m.update(b)
    for p,old in zip(m.target_critics[2].parameters(),before):assert torch.equal(p,old)
