"""Actual 1024-world production adapter, including repeated masked resets."""
import time
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
from tests.test_v410_fullflow_checkpoint_resume import _actor_policy_v410


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_1024_worlds_92d_fp32_masked_resets():
    env = WarpOneHopZeroSyncAdapter(1024, device='cuda:0', horizon=8,
        obs_schema_v404='v404_92d_xue_zhang')
    obs = env.reset(seed=44)
    torch.cuda.synchronize()
    start = time.perf_counter()
    episodes = 0
    for tick in range(24):
        action, destination = _actor_policy_v410(obs, tick)
        _, reward, _, _, done, info = env.step(action, destination, auto_reset=True)
        obs = info['reset_obs']
        assert obs.shape == (1024, 6, 92)
        assert obs.dtype == torch.float32 and reward.dtype == torch.float32
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert torch.all(info['overflow'] == 0)
        episodes += int(done.sum().item())
    torch.cuda.synchronize()
    assert episodes >= 3 * 1024
    free, total = torch.cuda.mem_get_info()
    print({'worlds': 1024, 'ticks': 24, 'episodes': episodes,
        'seconds': time.perf_counter() - start, 'free_bytes': free, 'total_bytes': total})
