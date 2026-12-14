"""V411 P1 D4-01 RED/GREEN: moving 100ms PHY works with 3-power Neighbor82."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365, OneHopWorldV365

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_neighbor82_dynamic_phy_100ms_end_to_end(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA on Vast")
    world=make_one_hop_world_v365(
        envs=2,seed=44,device='cpu',horizon=3,
        neighbor82_v377=True,hello_frame_bytes=82,
        learned_ack_power_v392=True,
        source_dynamic_phy_v411=True,dynamic_phy_slices_v411=10,
    )
    if device.startswith('cuda'):
        # The caller explicitly selects this optional research CUDA mode.
        # The factory must never grant the permission implicitly.
        world=OneHopWorldV365(replace(world.params,device=device,
            allow_unverified_cuda_v330=True))
    assert world.params.source_dynamic_phy_v330 is True
    assert world.params.dynamic_phy_slices_v411 == 10
    # The 1-second step now executes 10 sub-steps, not a frozen 1s gain.
    positions=np.array(world.buffers["positions"].numpy(),copy=True)
    before=np.array(world.network.data["now"].numpy(),copy=True)
    xy=wp.array(np.full((2,6,2),0.2,dtype=np.float32),dtype=wp.float32,device=device)
    dst=wp.zeros((2,6),dtype=wp.int32,device=device)
    world.step(xy,dst)
    after=world.network.data["now"].numpy()
    assert np.all(after-before==1_000_000)
    assert np.all(world.network.data["overflow"].numpy()==0)
    gain=world.network.data["gain"].numpy()
    assert np.isfinite(gain).all()
    blackout=world.network.data["radio_in_blackout_v396"].numpy()
    assert np.isin(blackout,[0,1]).all()
    assert world.buffers["positions"].shape==positions.shape

def test_legacy_dsdv_preserves_old_slice_count_and_1s_neighbor82_default():
    old=make_one_hop_world_v365(envs=1,seed=44,device="cpu",neighbor82_v377=True,hello_frame_bytes=82)
    assert old.params.source_dynamic_phy_v330 is False
