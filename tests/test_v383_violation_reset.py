import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284

def test_violation_diagnostics_obey_selective_episode_reset_and_blocked_step():
    w=make_one_hop_world_v365(envs=2,hello_frame_bytes=82,neighbor82_v377=True)
    b=w.buffers;b['zhang_violations'].fill_(7)
    w.reset(np.array([True,False]))
    assert (b['zhang_violations'].numpy()[0]==0).all()
    assert (b['zhang_violations'].numpy()[1]==7).all()
    b['zhang_violations'].fill_(7)
    blocked=wp.full(2,1,dtype=wp.uint8,device='cpu')
    w._launch(_zhang_penalty_v284,2,[b['positions'],b['battery'],w.build_wp,
        len(w.buildings),w.b_stride,50.,b['reward'],b['reward_components'],
        b['safety_reason'],b['zhang_violations'],blocked,30.,20.])
    # D5-18 intentional semantic correction (RED on former expectation):
    # blocked step is a no-op; preserve the final violation evidence until
    # the *selective episode reset* clears the selected world's counters.
    assert (b['zhang_violations'].numpy()==7).all()
