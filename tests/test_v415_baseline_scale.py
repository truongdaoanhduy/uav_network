"""The user's retained 91D baseline on 1024 real CUDA worlds."""
import pytest
import torch
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
from tests.test_v410_fullflow_checkpoint_resume import _actor_policy_v410


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires Vast GPU')
def test_1024_worlds_91d_three_rf_frozen_phy_eta0():
    env = WarpOneHopZeroSyncAdapter(1024, device='cuda:0', horizon=8)
    assert not env.world.params.source_dynamic_phy_v330
    assert env.world.params.ds_aoi_eta == 0
    assert env.learned_ack_power_v392
    obs = env.reset(seed=44)
    episodes = 0
    for tick in range(24):
        action, destination = _actor_policy_v410(obs, tick)
        _, reward, _, _, done, info = env.step(action, destination, auto_reset=True)
        obs = info['reset_obs']
        assert obs.shape == (1024, 6, 91)
        assert obs.dtype == reward.dtype == torch.float32
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert torch.all(info['overflow'] == 0)
        episodes += int(done.sum().item())
    assert episodes >= 3072
    print({'schema': 'v395_91d', 'worlds': 1024, 'ticks': 24, 'episodes': episodes})
