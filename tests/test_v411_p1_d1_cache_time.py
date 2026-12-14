"""V411 P1 D1-01 true RED/GREEN: age-aware GCS DS cache must use post-tick t."""
import pytest
import warp as wp
import torch
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.state_v67 import NetworkBuffersV67
from zhang_xue.gpu.kernels.ds_fp32_core_v404 import _fuse_uq88_fp32_v404
from zhang_xue.gpu.gcs_ds_cache_v407 import prepare_gcs_ds_cache_v407

@wp.kernel
def oracle_post_tick_v411(
    net: NetworkBuffersV67,
    episode_step: wp.array(dtype=wp.int32),
    expect: wp.array3d(dtype=wp.float32),
    logm:float, eta:float
):
    e,c=wp.tid()
    # Reward's authoritative time in ds_fp32_reward_v404._reward_fp32_v404.
    t=int(episode_step[e])+1
    mass=_fuse_uq88_fp32_v404(net,e,6,c,t,logm,eta,0,1)
    expect[e,c,0]=mass[0]
    expect[e,c,1]=mass[1]
    expect[e,c,2]=mass[2]

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_p1_cache_age_uses_reward_post_tick(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA tested on Vast")
    w=make_one_hop_world_v365(envs=1,seed=44,device=device,neighbor82_v377=True,hello_frame_bytes=82)
    b=w.buffers
    net=w.network.data
    cell=15
    torch_view=wp.to_torch
    torch_view(net["ledger_gen"])[0,6,0,cell]=0
    torch_view(net["ledger_pos"])[0,6,0,cell]=256
    torch_view(net["ledger_neg"])[0,6,0,cell]=0
    torch_view(b["episode_step"])[0]=4
    target=wp.zeros((1,400,3),dtype=wp.float32,device=device)
    w._launch(oracle_post_tick_v411,(1,400),[
        w.network.state,b["episode_step"],target,float(w.logmf),0.25])
    w._launch(prepare_gcs_ds_cache_v407,(1,400),[
        w.network.state,b["episode_step"],b["gcs_tp_active"],
        b["gcs_tp_active_pre_reward_v407"],b["gcs_ds_cache_v407"],
        float(w.logmf),0.25,0,1,b["step_blocked"],1])
    actual=wp.to_torch(b["gcs_ds_cache_v407"])[0,cell].cpu()
    expected=wp.to_torch(target)[0,cell].cpu()
    assert torch.allclose(actual,expected,atol=0,rtol=0),f"cache={actual.tolist()} reward-time oracle={expected.tolist()}"
