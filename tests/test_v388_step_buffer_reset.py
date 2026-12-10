"""Selective episode reset must clear all transient mission energy buffers."""
import numpy as np
import pytest
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

@pytest.mark.parametrize('key',['battery_pre_motion_v384','step_radio_energy_j','preflight_retire_v383','step_retired_writeoff_j'])
def test_transient_mission_buffers_follow_selected_episode_reset(key):
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers[key];b.fill_(7)
    w.reset(np.array([True,False]))
    assert not b.numpy()[0].any(),(key,b.numpy()[0])
    assert (b.numpy()[1]==7).all()
