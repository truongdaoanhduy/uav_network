"""Exercise the supported frozen-PHY 91D profile through its full 1000-tick horizon."""
import numpy as np
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_full_horizon_terminal_freeze_and_selected_reset(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    env=WarpOneHopZeroSyncAdapter(2,device=device,seed=44,horizon=1000)
    obs=env.reset(seed=44)
    action=torch.zeros((2,6,5),device=device)
    action[...,2:]=1.0
    checkpoint=None
    for tick in range(1,1001):
        # Destination selection sees only the received-HELLO action mask.
        dest=torch.where(obs[...,-1]>.5,7,0).to(torch.uint8)
        obs,reward,term,trunc,done,info=env.step(action,dest,auto_reset=False)
        assert obs.shape==(2,6,91) and obs.dtype==torch.float32
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
        assert torch.all(info['overflow']==0),f'MAC fault at tick {tick}'
        assert torch.all(info['energy_j']>=0.)
        if tick<1000:assert not done.any(),f'Unexpected hover termination at tick {tick}'
        if tick==999:
            checkpoint=env.state_dict()
            env.load_state_dict(checkpoint)
    assert done.all() and trunc.all() and not term.any()
    b,n=env.world.buffers,env.world.network.data
    np.testing.assert_array_equal(b['episode_step'].numpy(),[1000,1000])
    assert np.all(b['battery'].numpy()>0.)
    frozen={k:n[k].numpy().copy() for k in ['now','event_count','stats_gcs']}
    positions=b['positions'].numpy().copy()
    battery=b['battery'].numpy().copy()
    for _ in range(3):
        obs,reward,_,_,_,info=env.step(action,dest,auto_reset=False)
        assert torch.all(reward==0.) and torch.all(info['energy_j']==0.)
    for key,value in frozen.items():np.testing.assert_array_equal(n[key].numpy(),value)
    np.testing.assert_array_equal(b['positions'].numpy(),positions)
    np.testing.assert_array_equal(b['battery'].numpy(),battery)
    # Public world reset selects one lane; the completed sibling stays frozen.
    with env._warp_scope():
        env.world.reset(done=np.array([1,0],dtype=np.uint8))
    obs=env._read_obs()
    dest=torch.where(obs[...,-1]>.5,7,0).to(torch.uint8)
    _,reward,_,_,done,info=env.step(action,dest,auto_reset=False)
    np.testing.assert_array_equal(b['episode_step'].numpy(),[1,1000])
    assert int(n['now'].numpy()[1])==int(frozen['now'][1])
    np.testing.assert_array_equal(b['positions'].numpy()[1],positions[1])
    assert not bool(done[0]) and bool(done[1])
    assert reward[1]==0. and info['energy_j'][1]==0.
