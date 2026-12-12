import copy
import pytest
import torch
from uav_baselines import Config,MATD3


def test_legacy_default_activation_checkpoint_loads_but_override_mismatch_rejects():
    cfg=Config(agents=2,obs_dim=3,cont_dim=1,hidden=8)
    original=MATD3(cfg);legacy=copy.deepcopy(original.checkpoint())
    legacy['config'].pop('actor_activation');legacy['config'].pop('critic_activation')
    restored=MATD3(cfg);restored.restore(legacy,restore_rng=False)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in original.state_dict().items())
    changed=MATD3(Config(agents=2,obs_dim=3,cont_dim=1,hidden=8,actor_activation='relu'))
    with pytest.raises(ValueError,match='semantic config mismatch'):
        changed.restore(legacy,restore_rng=False)
