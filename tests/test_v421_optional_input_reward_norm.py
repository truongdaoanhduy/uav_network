"""V421 normalization is explicit, preserves replay, and travels with learner checkpoints."""
import copy

import pytest
import torch

from baselines_clean.input_reward_norm_v421 import InputRewardNormMATD3V421


def model(**kwargs):
    return InputRewardNormMATD3V421(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,
        hidden_dims=(8,8),device='cpu',normalizer_num_envs=4,policy_delay=1,**kwargs)


def samples():
    obs=torch.randn(4,2,12);obs[...,9]=1
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(4,2,2),
        reward=torch.randn(4),terminated=torch.zeros(4),truncated=torch.zeros(4))


def test_input_and_reward_norm_are_disabled_by_default():
    n=model()
    assert not hasattr(n,'obs_norm') and not hasattr(n,'rew_norm')


def test_enabled_normalizers_update_once_per_rollout_and_never_rewrite_replay():
    n=model(obs_normalization=True,reward_normalization=True)
    data=samples();original=copy.deepcopy(data)
    n.update_normalizers(data['obs'],data['reward'],data['terminated'].bool())
    assert int(n.obs_norm.count)==8 and int(n.rew_norm.count)==4
    for _ in range(4):n.update(data)
    assert int(n.obs_norm.count)==8 and int(n.rew_norm.count)==4
    for key,value in original.items():assert torch.equal(data[key],value),key


def test_observation_normalizer_preserves_alive_and_route_mask_coordinates():
    n=InputRewardNormMATD3V421(num_agents=2,obs_dim=20,cont_dim=5,disc_dim=8,
        hidden_dims=(8,8),device='cpu',obs_normalization=True)
    obs=torch.randn(4,2,20);obs[...,9]=1;obs[...,-8:]=torch.randint(0,2,(4,2,8)).float()
    n.obs_norm.update(obs)
    transformed=n.obs_norm.normalize(obs)
    assert torch.equal(transformed[...,9],obs[...,9])
    assert torch.equal(transformed[...,-8:],obs[...,-8:])


def test_eval_cannot_learn_validation_observations_or_rewards():
    n=model(obs_normalization=True,reward_normalization=True)
    n.eval();before=copy.deepcopy(n.state_dict());data=samples()
    n.update_normalizers(data['obs'],data['reward'],data['terminated'].bool())
    n.act(data['obs'],explore=False)
    for key,value in before.items():assert torch.equal(value,n.state_dict()[key]),key


def test_normalizer_checkpoint_restores_actor_and_exact_next_update(tmp_path):
    n=model(obs_normalization=True,reward_normalization=True,hidden_norm='layernorm')
    data=samples();n.update_normalizers(data['obs'],data['reward'],data['terminated'].bool());n.update(data)
    path=tmp_path/'normalized.pt';n.save(path)
    restored=model(obs_normalization=True,reward_normalization=True,hidden_norm='layernorm')
    restored.load(path)
    assert torch.equal(n.act(data['obs'],explore=False)[0],restored.act(data['obs'],explore=False)[0])
    state=torch.get_rng_state();n.update(data);torch.set_rng_state(state);restored.update(data)
    for key,value in n.state_dict().items():assert torch.equal(value,restored.state_dict()[key]),key
    with pytest.raises(ValueError,match='contract mismatch'):
        model(hidden_norm='layernorm').load(path)
