import copy
import pytest
import torch
from uav_network.algorithms.baselines.vanilla import VanillaMATD3
from uav_network.algorithms.baselines.vanilla_masac import VanillaMASAC
from uav_network.algorithms.baselines.vanilla import masked_st_gumbel_softmax


def data():
    obs=torch.ones(4,2,12)
    return dict(obs=obs,next_obs=obs.clone(),state=obs.flatten(1),next_state=obs.flatten(1).clone(),
        act_cont=torch.zeros(4,2,2),act_disc=torch.nn.functional.one_hot(torch.zeros(4,2,dtype=torch.long),3).float(),
        rewards=torch.ones(4,1),dones=torch.zeros(4,1),mask=torch.ones(4,2,3,dtype=torch.bool),
        next_mask=torch.ones(4,2,3,dtype=torch.bool))


@pytest.mark.parametrize('cls',[VanillaMATD3,VanillaMASAC])
def test_all_dead_vanilla_update_freezes_every_model_tensor(cls):
    m=cls(obs_dim=12,state_dim=24,num_agents=2,cont_dim=2,disc_dim=3,hidden_sizes=(8,8))
    b=data();m.update(b)
    before=copy.deepcopy(m.actor.state_dict());critic=copy.deepcopy(m.critic.state_dict())
    count=m.total_updates;b['obs'][...,9]=0
    assert m.update(b)=={}
    assert m.total_updates==count
    for k,v in m.actor.state_dict().items():assert torch.equal(v,before[k])
    for k,v in m.critic.state_dict().items():assert torch.equal(v,critic[k])


def test_vanilla_discrete_temperature_has_no_momentum_drift_on_silent_only_rows():
    m=VanillaMASAC(obs_dim=12,state_dim=24,num_agents=2,cont_dim=2,disc_dim=3,hidden_sizes=(8,8))
    b=data();m.update(b);before=m.log_alpha_d.detach().clone()
    b['mask'][...]=False;b['mask'][...,0]=True
    m.update(b)
    assert torch.equal(m.log_alpha_d,before)


def test_masked_category_cannot_win_against_an_extreme_valid_logit():
    logits=torch.tensor([[[-1.e10,0.,0.]]])
    mask=torch.tensor([[[True,False,False]]])
    choice=masked_st_gumbel_softmax(logits,mask,add_gumbel_noise=False)
    assert choice.tolist()==[[[1.,0.,0.]]]
