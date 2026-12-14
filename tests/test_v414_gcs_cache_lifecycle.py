"""Ephemeral DS cache uses explicit reward time and preserves blocked lanes."""
from dataclasses import replace
import math
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
from zhang_xue.gpu.mission_v79_reward_dispatch_v405 import launch_reward_v405


def world():
    return make_one_hop_world_v365(envs=1, device='cpu', seed=44,
        neighbor82_v377=True, hello_frame_bytes=82)


def test_reset_cache_is_vacuous_mass():
    w=world()
    cache=w.buffers['gcs_ds_cache_v407'].numpy()
    np.testing.assert_array_equal(cache[...,0:2],0.)
    np.testing.assert_array_equal(cache[...,2],1.)


def test_standalone_cache_uses_current_tick():
    w=world(); b=w.buffers; n=w.network.data
    w.params=replace(w.params,static_raw_count=False,ds_aoi_eta=.2)
    wp.to_torch(n['ledger_gen'])[0,6,0,0]=0
    wp.to_torch(n['ledger_pos'])[0,6,0,0]=512
    wp.to_torch(b['episode_step'])[0]=5
    apply_zhang_reward_v288(w)
    expected=math.exp(w.logmf*2*math.exp(-1))
    assert abs(float(b['gcs_ds_cache_v407'].numpy()[0,0,2])-expected)<1e-6


def test_reward_cache_preserves_previously_done_world():
    w=world(); b=w.buffers
    b['gcs_ds_cache_v407'].fill_(.25)
    b['done'].fill_(1); b['step_blocked'].fill_(1)
    launch_reward_v405(w)
    np.testing.assert_array_equal(b['gcs_ds_cache_v407'].numpy(),.25)


def test_checkpoint_load_invalidates_ephemeral_cache():
    w=world(); state=w.export_state_dict()
    w._gcs_ds_cache_prepared_for_apply_v407=True
    w.buffers['gcs_ds_cache_v407'].fill_(.25)
    w.load_state_dict(state)
    assert not w._gcs_ds_cache_prepared_for_apply_v407
    np.testing.assert_array_equal(w.buffers['gcs_ds_cache_v407'].numpy()[...,2],1.)
