import pytest
from uav_network.algorithms.configuration.schema import LearnerConfig

@pytest.mark.parametrize('vectorized',[False,True])
def test_unimplemented_masac_bn_cannot_be_silently_ignored(vectorized):
    c=LearnerConfig();c.runtime.algorithm='masac'
    c.runtime.vectorize_critics=vectorized;c.masac.critic_batch_norm=True
    with pytest.raises(ValueError,match='MASAC.*BatchNorm|MASAC.*batch_norm'):
        c.validate()
