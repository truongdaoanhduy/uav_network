"""Executable regressions for independently reproduced V417 adapter/reset defects."""
import numpy as np
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter


def adapter(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast CUDA')
    env=WarpOneHopZeroSyncAdapter(2,device=device,seed=44,horizon=12)
    return env


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('head',[2,3,4])
@pytest.mark.parametrize('auto_reset',[False,True])
def test_rejected_rf_request_cannot_poison_terminal_observation(device,head,auto_reset):
    env=adapter(device)
    cont=torch.zeros((2,6,5),dtype=torch.float32,device=device)
    disc=torch.zeros((2,6),dtype=torch.int64,device=device)
    cont[0,0,head]=float('nan')
    next_obs,reward,term,trunc,done,info=env.step(cont,disc,auto_reset=auto_reset)
    reset_obs=info['reset_obs']
    assert info['overflow'][0].item()!=0
    assert torch.isfinite(next_obs).all(), 'Rejected RF action contaminated terminal next_obs'
    assert torch.isfinite(reset_obs).all()
    assert torch.isfinite(reward).all()
    if not auto_reset:
        for prior,key in [(env.prior_hello,'hello_power_setting'),(env.prior_data,'data_power_setting'),(env.prior_ack,'ack_power_setting_v392')]:
            torch.testing.assert_close(prior,wp.to_torch(env.world.network.data[key])[:,:6])


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_auto_reset_done_alias_clears_both_locks_and_preserves_sibling(device):
    env=adapter(device);w=env.world.buffers
    w['done'].assign(np.array([1,0],np.uint8))
    w['post_step_blocked'].assign(np.array([1,1],np.uint8))
    w['step_blocked'].assign(np.array([1,1],np.uint8))
    sibling=w['positions'].numpy()[1].copy();episode=w['episode_id'].numpy().copy()
    env.world.auto_reset_gpu()
    assert w['done'].numpy()[0]==0
    assert w['step_blocked'].numpy()[0]==0
    assert w['post_step_blocked'].numpy()[0]==0, 'Reset consumed its aliased selection before clearing locks'
    assert w['post_step_blocked'].numpy()[1]==1
    np.testing.assert_array_equal(w['positions'].numpy()[1],sibling)
    assert w['episode_id'].numpy()[0]==episode[0]+1
    assert w['episode_id'].numpy()[1]==episode[1]
