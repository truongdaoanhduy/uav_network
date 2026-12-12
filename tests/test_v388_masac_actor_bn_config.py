"""Unsupported actor BatchNorm cannot silently become a different MASAC model."""
import pytest
from uav_network.algorithms.configuration.schema import LearnerConfig

@pytest.mark.parametrize('value',[True,1,'true'])
def test_masac_actor_batchnorm_configuration_is_explicitly_rejected(value):
    c=LearnerConfig();c.runtime.algorithm='masac';c.masac.actor_batch_norm=value
    with pytest.raises(ValueError,match='MASAC|boolean'):c.validate()
