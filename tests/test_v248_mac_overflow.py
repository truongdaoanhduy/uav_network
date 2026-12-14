"""MAC event cap is an invalid simulator transition, not a successful partial tick."""
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params

CFG=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v242_energy220k_candidate.yaml'

def world(device,cap):
    if device.startswith('cuda') and not wp.is_cuda_available(): pytest.skip('CUDA unavailable')
    return WarpParallelMissionV80(GPUWorldV80Params.from_yaml(CFG,envs=2,device=device,seed=44,max_events=cap))

def step(w,graph=False):
    a=wp.zeros((2,6,2),dtype=wp.float32,device=w.device)
    d=wp.zeros((2,6),dtype=wp.int32,device=w.device)
    if graph:
        with wp.ScopedCapture(device=w.device) as c: w.step(a,d)
        wp.capture_launch(c.graph)
    else: w.step(a,d)

def assert_rejected(w,lanes):
    n=w.network.data;b=w.buffers
    np.testing.assert_array_equal(n['overflow'].numpy(),lanes)
    for k in ['done','failed','terminated']:
        np.testing.assert_array_equal(b[k].numpy(),lanes,err_msg=k)
    np.testing.assert_array_equal(b['truncated'].numpy(),[0,0])
    np.testing.assert_array_equal(b['safety_reason'].numpy(),np.asarray(lanes)*128)
    np.testing.assert_array_equal(b['termination_reason'].numpy(),np.asarray(lanes)*16)
    np.testing.assert_array_equal(b['reward'].numpy()[np.asarray(lanes,dtype=bool)],[-100]*sum(lanes))
    np.testing.assert_array_equal(b['reward_components'].numpy()[np.asarray(lanes,dtype=bool),4],[-100]*sum(lanes))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_reset_warmup_overflow_is_invalid_before_epoch_commit(device):
    w=world(device,1)
    assert_rejected(w,[1,1])
    n=w.network.data;b=w.buffers
    assert np.all(n['now'].numpy()<600_000)
    np.testing.assert_array_equal(n['mission_epoch_us'].numpy(),[0,0])
    np.testing.assert_array_equal(b['episode_step'].numpy(),[0,0])
    w.params.max_events=4096
    w.reset(np.array([0,1],dtype=np.uint8))
    assert_rejected(w,[1,0])
    np.testing.assert_array_equal(n['mission_epoch_us'].numpy(),[0,600_000])
