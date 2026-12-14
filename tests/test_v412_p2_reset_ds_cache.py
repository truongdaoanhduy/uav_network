"""V410-D1-03 D3-05: ephemeral GCS fusion caches invalidate on reset and never checkpoint."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_checkpoint_v383 import world_arrays


def test_masked_reset_invalidates_cached_gcs_ds_and_checkpoint_ephemera():
    world=make_one_hop_world_v365(envs=2,seed=44,device="cpu",
        hello_frame_bytes=82,neighbor82_v377=True,c3_gates_cognition_v401=True,horizon=12)
    a=world.buffers["gcs_ds_cache_v407"]
    t=world.buffers["gcs_tp_active_pre_reward_v407"]
    a.fill_(7.0)
    t.fill_(1)
    world._gcs_ds_cache_prepared_for_apply_v407=True
    reset=wp.array(np.array([1,0],np.uint8),dtype=wp.uint8,device="cpu")
    world._reset_with_device_mask(reset)
    assert not getattr(world,"_gcs_ds_cache_prepared_for_apply_v407",False)
    assert (a.numpy()[0,:,:2]==0).all()
    assert (a.numpy()[0,:,2]==1).all()
    assert (a.numpy()[1]==7).all()
    assert (t.numpy()[0]==0).all()
    assert (t.numpy()[1]==1).all()
    keys=world_arrays(world)
    assert "buffers/gcs_ds_cache_v407" not in keys
    assert "buffers/gcs_tp_active_pre_reward_v407" not in keys
