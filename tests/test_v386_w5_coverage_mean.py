"""W5 metric: a target-free episode has undefined coverage, not a zero sample."""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state,capture_completed_episodes,episode_summary


def test_mean_target_coverage_denominator_only_counts_defined_episodes():
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    truth=wp.to_torch(w.buffers['truth']);gcs=wp.to_torch(w.buffers['gcs_tp_active'])
    truth.zero_();gcs.zero_();truth[0,1]=1;gcs[0,1]=1
    wp.to_torch(w.buffers['done']).fill_(1)
    state=new_episode_state(2)
    capture_completed_episodes(w,torch.zeros(2),state)
    s=episode_summary(state)
    assert s['episodes']==2
    assert s['mean_target_coverage']==1.0, s
    assert s['mean_gcs_true_positives']==0.5
    # Multiple independent capture calls with reset do not alter denominator.
    w.reset(np.array([1,1],dtype=np.uint8))
    wp.to_torch(w.buffers['done']).fill_(1)
    truth.zero_();gcs.zero_();truth[1,2]=1;gcs[1,2]=1
    capture_completed_episodes(w,torch.zeros(2),state)
    s=episode_summary(state)
    assert s['episodes']==4
    assert s['mean_target_coverage']==1.0
