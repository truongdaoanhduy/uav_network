"""GPU acceptance only. Do NOT treat CPU skip as evidence of CUDA correctness."""
import pytest
import torch
import warp as wp
from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter

pytestmark=pytest.mark.skipif(not(torch.cuda.is_available() and wp.is_cuda_available()),reason='Real NVIDIA GPU + driver required')


def test_v395_nondefault_torch_cuda_stream_warp_obs_reward_and_3rf():
    # This checks the __init__/obs_dim/reset/step interop on a non-default stream.
    stream=torch.cuda.Stream(device=0)
    with torch.cuda.stream(stream):
        env=WarpOneHopZeroSyncAdapter(num_envs=2,device='cuda:0',seed=44,
            horizon=12,learned_ack_power_v392=True,strict_host_checks=False)
        assert env.obs_dim==91
        first=env.reset(seed=44)
        ac=torch.zeros((2,6,5),device='cuda:0',dtype=torch.float32)
        dc=torch.zeros((2,6),device='cuda:0',dtype=torch.int32)
        rewards=[]
        for _ in range(4):
            obs,r,term,trunc,done,info=env.step(ac,dc,auto_reset=True)
            rewards.append(r)
            assert obs.shape==(2,6,91)
            assert info['energy_j'].dtype==torch.float32
            assert info['collision'].dtype==torch.float32
    stream.synchronize() # test boundary, not per-step production sync
    assert torch.isfinite(first).all().item()
    assert all(torch.isfinite(x).all().item() for x in rewards)
    ack=wp.to_torch(env.world.network.data['ack_power_setting_v392'])
    assert (ack[:,:6].max().item()<=.100001)


def test_v395_seeded_cpu_cuda_initial_scene_parity():
    cpu=WarpOneHopZeroSyncAdapter(num_envs=1,device='cpu',seed=44,horizon=12,
        learned_ack_power_v392=True,strict_host_checks=True)
    gpu=WarpOneHopZeroSyncAdapter(num_envs=1,device='cuda:0',seed=44,horizon=12,
        learned_ack_power_v392=True,strict_host_checks=False)
    import numpy as np
    oc=cpu.reset(seed=2026)
    og=gpu.reset(seed=2026)
    torch.testing.assert_close(oc,og.cpu(),atol=1e-4,rtol=1e-5)
    for field in ('positions','truth','battery','episode_id','episode_step'):
        a=cpu.world.buffers[field].numpy()
        b=gpu.world.buffers[field].numpy()
        np.testing.assert_allclose(a,b,atol=1e-4,rtol=1e-6,err_msg=field)
