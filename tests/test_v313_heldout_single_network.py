"""Actual held-out stepping must use the same DSDV+A2A source config as training."""
from __future__ import annotations

import pytest
try:
    import torch
    import warp as wp
    from scripts.gpu.episode_metrics_v87 import evaluate_policy_heldout
    from scripts.gpu.train_fullflow import SCENARIO
except ImportError:
    torch=wp=None

DEVICES=['cpu'] + (['cuda:0'] if wp is not None and wp.is_cuda_available() else [])


class ZeroForcePolicy:
    def act_batch(self,obs,*,deterministic=True,return_tensors=True):
        from types import SimpleNamespace
        assert deterministic and return_tensors and obs.shape[-1]==95
        e,u,_=obs.shape
        return SimpleNamespace(
            continuous=torch.zeros((e,u,2),device=obs.device,dtype=torch.float32),
            destination=torch.ones((e,u),device=obs.device,dtype=torch.int64),
        )


@pytest.mark.parametrize('device',DEVICES)
def test_v313_heldout_source_matched_real_environment_steps(device):
    result=evaluate_policy_heldout(
        ZeroForcePolicy(),SCENARIO,
        ['w_loc_team=0.0','exploration_reward_mode=ds_ignorance'],
        episodes=2,eval_seed=10044,horizon=3,
        world_device=device,learner_device=device,
        actor_observation_mode='zhang_eq26_footprint95',
        zhang_force_action=True,zhang_reward_no_shield=True,
        zhang_reward_align_v288=True,
        uavnetsim_warp_a2a_v298=True,
        e2e_window=1,production_v313=True,
    )
    assert result['eval_episodes_requested']==2
    assert result['eval_seed']==10044
    assert result['network_profile']=='V313_DSDV_A2A_CANONICAL'
    assert result['network_episode_metrics']['world_count']==2
    assert result['network_episode_metrics']['completed_episodes_count']==result['completed_episodes']
    assert result['network_episode_metrics']['explicitly_finalized_heldout_worlds']==result['completed_episodes']
    assert result['network_episode_metrics']['active_episode_gcs_offered']==0
    assert result['network_episode_metrics']['scientific_pdr_counter_valid']
    assert result['overflow_checked_steps'] in (1,2,3)
