"""D2-C25: Normal distribution math must remain FP32 under FP16 actor heads."""
import torch
from uav_network.algorithms.core.models import HybridActor


def _extreme_std_actor(dtype):
    actor=HybridActor(observation_dim=4,destinations=3,hidden_sizes=[8,8],continuous_dim=2).to(dtype=dtype)
    with torch.no_grad():
        actor.log_std.weight.zero_()
        actor.log_std.bias.fill_(-20.)
        actor.mean.weight.zero_()
        actor.mean.bias.zero_()
    return actor


def test_fp16_logstd_minus20_has_finite_sac_probability_and_gradients_cpu():
    actor=_extreme_std_actor(torch.float16)
    obs=torch.zeros((6,4),dtype=torch.float16)
    for deterministic in (False,True):
        action,logp,probs,logs=actor.sample(obs,deterministic=deterministic)
        assert action.shape==(6,2)
        assert logp.shape==(6,)
        assert torch.isfinite(action).all()
        assert torch.isfinite(logp).all(),logp
        assert torch.isfinite(probs).all()
        assert torch.isfinite(logs).all()
        assert logp.dtype==torch.float32
    actor.zero_grad(set_to_none=True)
    (actor.sample(obs)[1].mean()).backward()
    assert torch.isfinite(actor.log_std.bias.grad).all()


def test_fp32_reference_and_ordinary_float32_sampling():
    actor=_extreme_std_actor(torch.float32)
    obs=torch.zeros((4,4),dtype=torch.float32)
    x=actor.sample(obs)
    assert torch.isfinite(x[1]).all()
    assert x[1].dtype==torch.float32
