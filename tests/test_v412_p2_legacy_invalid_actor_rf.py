"""D1-07 non-Neighbor82 strict=False invalid actor must not commit HELLO/DATA power."""
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_dsdv_invalid_actor_preserves_rf_on_non_strict():
    world=make_one_hop_world_v365(envs=1,seed=44,device="cpu",
        hello_frame_bytes=90,neighbor82_v377=False,horizon=12)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device="cpu")
    dst=wp.full((1,6),99,dtype=wp.int32,device="cpu")
    init_hello=world.network.data["hello_power_setting"].numpy().copy()
    init_data=world.network.data["data_power_setting"].numpy().copy()
    powers=torch.full((1,6),0.3,dtype=torch.float32)
    world.step_radio_power(xy,dst,powers,powers,strict=False)
    assert (world.network.data["hello_power_setting"].numpy()==init_hello).all()
    assert (world.network.data["data_power_setting"].numpy()==init_data).all()
    assert int(world.network.data["overflow"].numpy()[0])!=0
