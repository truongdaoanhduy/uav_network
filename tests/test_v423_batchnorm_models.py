"""V423 must really insert BN, freeze rollout/target statistics and preserve resume."""
import copy
import pytest
import torch


def make(algo, norm="batchnorm"):
    from baselines_clean.models_v423 import build_model_v423
    return build_model_v423(algo, hidden_norm=norm, num_agents=2, obs_dim=12,
                            cont_dim=2, disc_dim=0, hidden_dims=(8, 8), device="cpu")


def batch():
    obs=torch.randn(8,2,12);obs[...,9]=1
    return dict(obs=obs,next_obs=obs.clone(),act_cont=torch.zeros(8,2,2),
                reward=torch.randn(8),terminated=torch.zeros(8),truncated=torch.zeros(8))


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_default_model_contains_hidden_batchnorm_and_zero_penalty(algo):
    m=make(algo)
    assert sum(isinstance(x,torch.nn.BatchNorm1d) for x in m.actor.modules())==2
    assert sum(isinstance(x,torch.nn.BatchNorm1d) for x in m.critic.modules())==4
    for net in (m.actor.mlp.net, m.critic.q1.net, m.critic.q2.net):
        layers = list(net)
        for i, layer in enumerate(layers[:-1]):
            if isinstance(layer, torch.nn.Linear) and isinstance(layers[i+1], torch.nn.BatchNorm1d):
                assert layer.bias is None
    assert getattr(m.cfg,"pre_tanh_reg",0)==0


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_rollout_never_updates_batchnorm_and_is_batch_independent(algo):
    m=make(algo);m.update(batch())
    obs=batch()["obs"];before=copy.deepcopy(m.state_dict())
    a=m.act(obs[:1],explore=False)[0];b=m.act(obs,explore=False)[0][:1]
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    for key,value in before.items():assert torch.equal(value,m.state_dict()[key]),key


def test_masac_only_current_minibatch_updates_stats_not_target_or_policy_critic():
    m=make("masac");m.update(batch())
    for layer in m.actor.modules():
        if isinstance(layer,torch.nn.BatchNorm1d):assert layer.num_batches_tracked==1
    for layer in m.critic.modules():
        if isinstance(layer,torch.nn.BatchNorm1d):assert layer.num_batches_tracked==1
    assert not m.target_critic.training
    target_bufs = dict(m.target_critic.named_buffers())
    for key,value in m.critic.named_buffers():
        if "running_mean" in key:
            expected = torch.zeros_like(value).lerp(value, m.cfg.tau)
            torch.testing.assert_close(target_bufs[key], expected, rtol=1e-6, atol=1e-7)
        elif "running_var" in key:
            expected = torch.ones_like(value).lerp(value, m.cfg.tau)
            torch.testing.assert_close(target_bufs[key], expected, rtol=1e-6, atol=1e-7)
        else:
            assert torch.equal(value, target_bufs[key]), key


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_all_invalid_batch_cannot_drift_model_or_batchnorm(algo):
    m=make(algo);m.update(batch());before=copy.deepcopy(m.state_dict())
    data=batch();data["valid_mask"]=torch.zeros(8,dtype=torch.bool);m.update(data)
    for key,value in before.items():assert torch.equal(value,m.state_dict()[key]),key


@pytest.mark.parametrize("algo",["matd3","masac"])
def test_checkpoint_restores_bn_and_optimizer_and_rejects_norm_mismatch(tmp_path,algo):
    m=make(algo);m.update(batch());p=tmp_path/"model.pt";m.save(p)
    n=make(algo);n.load(p)
    data=batch();rng=torch.get_rng_state();m.update(data);torch.set_rng_state(rng);n.update(data)
    for key,value in m.state_dict().items():assert torch.equal(value,n.state_dict()[key]),key
    wrong=make(algo,"none");before=copy.deepcopy(wrong.state_dict())
    with pytest.raises(ValueError):wrong.load(p)
    for key,value in before.items():assert torch.equal(value,wrong.state_dict()[key]),key

def test_none_control_reproduces_canonical_updates_for_each_algorithm():
    from baselines_clean.matd3_benchmarl_fp32 import CanonicalMATD3FP32
    from baselines_clean.masac_benchmarl_fp32 import CanonicalMASACFP32
    for algo, cls in [("matd3",CanonicalMATD3FP32),("masac",CanonicalMASACFP32)]:
        kwargs=dict(num_agents=2,obs_dim=12,cont_dim=2,disc_dim=0,hidden_dims=(8,8),
                    device="cpu",xy_geometry="box",tau=.01,
                    p_min_w=.025,p_max_w=.1,power_cap_w=.1)
        torch.manual_seed(44);reference=cls(**kwargs)
        torch.manual_seed(44);candidate=make(algo,"none")
        for _ in range(3):
            data=batch();rng=torch.get_rng_state()
            reference.update(data);torch.set_rng_state(rng);candidate.update(data)
        for key,value in reference.state_dict().items():
            assert torch.equal(value,candidate.state_dict()[key]),(algo,key)
