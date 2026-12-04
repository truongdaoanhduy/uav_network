"""Geometry sensitivity and CPU/Warp parity for a civil SAR RF model."""
from pathlib import Path
import math

import numpy as np
import pytest
import warp as wp

from zhang_xue.communication.common import link_path_gain
from zhang_xue.gpu.kernels.phy_v67 import G0_1M, compute_channel_gain_v67, compute_channel_gain_v67_np
from zhang_xue.gpu.kernels.roof_diffraction_v250 import knife_edge_db, roof_loss_rect_db
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

MODEL = "rooftop_knife_edge"
CFG = Path("research/zhang_xue/configs/scenario_v250_energy220k_h1200_rooftop.yaml")
B = (500.0, 500.0, 40.0, -50.0)


def test_geometry_and_itu_edge():
    assert knife_edge_db(-1.0) == 0.0
    assert knife_edge_db(0.0) == pytest.approx(6.033, abs=.005)
    a, z = [100,500,50], [900,500,50]
    loss = roof_loss_rect_db(a,z,B)
    assert loss == pytest.approx(roof_loss_rect_db(z,a,B))
    assert loss > 12
    assert roof_loss_rect_db([100,500,120],[900,500,120],B) == 0
    assert roof_loss_rect_db([100,350,50],[900,350,50],B) == 0
    n = link_path_gain(a,z,[B],[],obstacle_model=MODEL)
    assert n == pytest.approx(G0_1M/(800**2)*10**(-loss/10))
    assert link_path_gain(a,z,[B,B],[],obstacle_model=MODEL) == n
    assert link_path_gain(a,z,[B],[(2,10,100)],obstacle_model=MODEL,blackout_shape="circle_m")==0.0
    with pytest.raises(ValueError):
        roof_loss_rect_db(a,z,(500,500,40,75))


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_warp_matches_np(device):
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    p=np.array([[[100,500,50],[900,500,50],[900,375,0],
                 [100,500,120],[900,500,120],[125,125,50]]],np.float32)
    bs=np.array([B,[600,600,65,-38]],np.float32)
    z=np.array([[2,2,100]],np.int32)
    alive=np.ones((1,6),np.uint8)
    ref=compute_channel_gain_v67_np(p,bs,z,2,20,50,alive,obstacle_model=MODEL,blackout_shape="circle_m")
    w=lambda x,d:wp.array(x,dtype=d,device=device)
    g=wp.zeros((1,6,6),dtype=wp.float32,device=device)
    wp.launch(compute_channel_gain_v67,dim=(1,6),inputs=[
        w(p,wp.float32),w(alive,wp.uint8),w(bs,wp.float32),w(z,wp.int32),g,6,2,1,2,20,50.0,3,12.0,2,1,2],device=device)
    out=g.numpy()
    np.testing.assert_allclose(out,ref,rtol=2e-5,atol=1e-14)
    np.testing.assert_allclose(out,out.swapaxes(1,2),rtol=2e-5,atol=1e-14)


def test_active_roof_preset_and_horizon():
    p=GPUWorldV80Params.from_yaml(CFG,envs=2,device="cpu",seed=44)
    assert (p.obstacle_model,p.horizon,p.pd,p.pf,p.uav_alt_m)==(MODEL,1200,.9,.1,50.)
    w=WarpParallelMissionV80(p)
    assert not w.buffers["failed"].numpy().any()
    a=wp.zeros((2,6,2),dtype=wp.float32,device="cpu")
    d=wp.zeros((2,6),dtype=wp.int32,device="cpu")
    w.step(a,d)
    assert not w.network.data["overflow"].numpy().any()
    assert not w.buffers["failed"].numpy().any()
