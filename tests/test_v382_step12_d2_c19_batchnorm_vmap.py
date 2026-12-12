"""D2-C19: BN running buffers cannot be silently shared under torch.vmap."""
import pytest
import torch
from uav_network.algorithms.configuration.schema import LearnerConfig
from uav_network.algorithms.core.models import TwinCritic
from uav_network.algorithms.core.parallel_critics import critic_values


def test_vectorize_plus_bn_is_invalid_before_training_starts():
    cfg=LearnerConfig()
    cfg.runtime.vectorize_critics=True
    cfg.matd3.critic_batch_norm=True
    with pytest.raises(ValueError,match='(batch.norm|BatchNorm).*vectoriz|vectoriz.*(batch.norm|BatchNorm)'):
        cfg.validate()


@pytest.mark.parametrize('training',[True,False])
def test_parallel_critic_rejects_stateful_bn_buffers(training):
    models=[TwinCritic(4,2,3,[8,8],continuous_dim=2,batch_norm=True) for _ in range(2)]
    for m in models:
        m.train(training)
    state=torch.randn(8,4)
    actions=torch.randn(8,2,5)
    with pytest.raises(ValueError,match='(BatchNorm|buffers|stateful)'):
        critic_values(models,state,actions,vectorized=True)
    # Choosing the explicitly sequential implementation remains valid.
    output=critic_values(models,state,actions,vectorized=False)
    assert all(torch.isfinite(t).all() for t in output)


def test_non_batchnorm_vectorized_matches_sequential():
    models=[TwinCritic(4,2,3,[8,8],continuous_dim=2,batch_norm=False) for _ in range(2)]
    state=torch.randn(8,4)
    actions=torch.randn(8,2,5)
    vec=critic_values(models,state,actions,vectorized=True)
    seq=critic_values(models,state,actions,vectorized=False)
    for a,b in zip(vec,seq): torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)
