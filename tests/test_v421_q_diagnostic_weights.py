"""Invalid replay samples cannot influence plotted Q statistics."""
from types import SimpleNamespace

import pytest
import torch

from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
from baselines_clean.v419_wandb_training_hook import V419WandbTrainingHook


@pytest.mark.parametrize('cls',[CanonicalMATD3FP32,CanonicalMASACFP32])
@pytest.mark.parametrize('shared',[True,False])
def test_canonical_q_means_use_the_critic_loss_validity_weights(cls,shared):
    m=cls(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,hidden_dims=(8,8),
        share_param=shared,device='cpu',gamma=0.)
    obs=torch.randn(4,2,12);obs[...,9]=1;obs[2,1,9]=0
    valid=torch.tensor([True,False,True,False])
    reward=torch.tensor([0.,20.,2.,30.])
    data=dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(4,2,2),reward=reward,
        terminated=torch.zeros(4),truncated=torch.zeros(4),valid_mask=valid)
    observed=[]
    handle=m.critic.register_forward_hook(lambda module,args,out:observed.append([x.detach().clone() for x in out]))
    try:metrics=m.update(data)
    finally:handle.remove()
    alive=obs[...,9]>.5
    weight=(valid & alive.any(-1)).float() if shared else (valid[:,None]&alive).float()
    target=reward if shared else reward[:,None].expand_as(weight)
    for key,value in zip(('q1_mean','q2_mean','target_q_mean'),[*observed[0],target]):
        expected=(value*weight).sum()/weight.sum()
        torch.testing.assert_close(metrics[key],expected)


def test_window_q_means_pool_valid_samples_and_omit_empty_batches(tmp_path):
    h=V419WandbTrainingHook(SimpleNamespace(wandb_online=False,checkpoint_dir=tmp_path),
        seed=44,start_step=0,device=torch.device('cpu'))
    for value,count in [(10.,1.),(20.,3.),(9999.,0.)]:
        h.update({'q1_mean':torch.tensor(value),'critic_valid_samples':torch.tensor(count)})
    result=h.finish_window(torch.stack(h.extra_tensors()).tolist())
    assert result['q1_mean']==17.5
