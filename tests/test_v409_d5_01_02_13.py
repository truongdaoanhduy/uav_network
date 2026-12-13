"""V409 domain5 RED/GREEN: exact trailing mask, Xue 92D, live KPI handling."""
import pytest
import torch
import numpy as np

from baselines_clean.unified_e2e_train_eval_2xt4 import WarpOneHopZeroSyncAdapter
from baselines_clean.matd3_benchmarl_fp32 import Neighbor82ActionAdapter
from baselines_clean.domain5_kpis_v404 import mean_blackout_age_alive_v404

@pytest.mark.parametrize("device", ["cpu","cuda:0"])
def test_d5_01_92d_last8_discrete_mask_is_bit_exact(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('Vast CUDA only')
    a=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=6,
                               obs_schema_v404="v395_91d")
    b=WarpOneHopZeroSyncAdapter(num_envs=2,device=device,seed=44,horizon=6,
                               obs_schema_v404="v404_92d_xue_zhang")
    adapter=Neighbor82ActionAdapter(cont_dim=5,disc_dim=8)
    for step in range(3):
        if step==0:
            x=a.reset(seed=44)
            y=b.reset(seed=44)
        else:
            zeros=torch.zeros((2,6,5),dtype=torch.float32,device=device)
            silence=torch.zeros((2,6),dtype=torch.int32,device=device)
            x=a.step(zeros,silence,auto_reset=False)[0]
            y=b.step(zeros,silence,auto_reset=False)[0]
        assert x.shape==(2,6,91)
        assert y.shape==(2,6,92)
        torch.testing.assert_close(y[...,84:92],x[...,83:91],rtol=0,atol=0)
        alive=x[...,9]>0.5
        m91=adapter.get_valid_disc_mask(x,alive)
        m92=adapter.get_valid_disc_mask(y,alive)
        assert torch.equal(m91,m92)
        assert bool(m92[...,0].all())
        actual_stale=torch.where(alive,torch.clamp(
            b.wp.to_torch(b.world.buffers["blackout_staleness_norm"]).to(device=device),0.,1.),
            torch.zeros_like(y[...,83]))
        torch.testing.assert_close(y[...,83],actual_stale,rtol=0,atol=0)

@pytest.mark.parametrize("device", ["cpu","cuda:0"])
def test_d5_13_aoi_alive_nan_never_poisoned(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('Vast CUDA only')
    age=torch.tensor([[2.,float('nan'),4.],[float('nan'),float('inf'),0.]],
         dtype=torch.float32,device=device)
    alive=torch.tensor([[5,0,1],[0,0,0]],dtype=torch.uint8,device=device)
    val,cnt=mean_blackout_age_alive_v404(age,alive)
    torch.testing.assert_close(val,torch.tensor([3.,0.],device=device),rtol=0,atol=0)
    torch.testing.assert_close(cnt,torch.tensor([2.,0.],device=device),rtol=0,atol=0)

@pytest.mark.parametrize("device", ["cpu","cuda:0"])
def test_d5_02_canonical_world_launches_symmetric_reward_fp32(device,monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('Vast CUDA only')
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,device=device,seed=44,horizon=4,
        neighbor82_v377=True,hello_frame_bytes=82,learned_ack_power_v392=True)
    from zhang_xue.gpu.kernels.ds_fp32_reward_v404 import _reward_fp32_v404
    from zhang_xue.gpu.kernels.mission_v79_kernels import _reward_v79
    names=[]
    orig=w._launch
    def spy(kernel,*args,**kwargs):
        names.append(kernel)
        return orig(kernel,*args,**kwargs)
    monkeypatch.setattr(w,'_launch',spy)
    import warp as wp
    xy=wp.zeros((1,6,2),dtype=wp.float32,device=device)
    dst=wp.zeros((1,6),dtype=wp.int32,device=device)
    pw=torch.full((1,6),.075,dtype=torch.float32,device=device)
    w.step_radio_power(xy,dst,pw,pw,ack_power_w=pw)
    assert _reward_fp32_v404 in names
    assert _reward_v79 not in names
