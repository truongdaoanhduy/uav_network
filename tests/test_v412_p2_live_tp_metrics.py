"""P2 D3-01: terminal rollouts must report live TP when TP unlatching is enabled."""
from types import SimpleNamespace
import numpy as np
import torch
import warp as wp
import pytest
from scripts.gpu.one_hop_episode_metrics_v383 import new_episode_state, capture_completed_episodes


@pytest.mark.parametrize("unlatch,expected",[ (True,1), (False,2) ])
def test_terminal_metrics_follow_live_tp_contract(unlatch,expected):
    arrays={
        "done":np.array([1],np.uint8),
        "truth":np.array([[1,1,1]],np.uint8),
        "gcs_tp":np.array([[1,1,0]],np.uint8),
        "gcs_tp_active":np.array([[1,0,0]],np.uint8),
        "gcs_fp_ever":np.array([[0,0,0]],np.uint8),
        "episode_id":np.array([1],np.int32),
        "episode_step":np.array([5],np.int32),
        "termination_reason":np.array([0],np.int32),
        "terminated":np.array([1],np.uint8),
        "truncated":np.array([0],np.uint8),
    }
    world=SimpleNamespace(params=SimpleNamespace(enable_tp_unlatch=unlatch),
        buffers={k:wp.array(v,device="cpu") for k,v in arrays.items()})
    state=new_episode_state(1)
    capture_completed_episodes(world,torch.zeros(1),state)
    assert state["recent"][-1]["gcs_true_positives"]==expected
    assert state["recent"][-1]["target_coverage"]==pytest.approx(expected/3)
