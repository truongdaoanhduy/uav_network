"""The standalone V79 API preserves completed lanes and configured motion caps."""
from dataclasses import replace
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params,WarpParallelMissionV79


def test_done_v79_lane_does_not_advance_clock_motion_or_belief():
    w=WarpParallelMissionV79(GPUWorldV79Params(envs=2,device='cpu'))
    b=w.buffers;n=w.network.data
    done=b['done'].numpy();done[0]=1;b['done'].assign(done)
    before={k:b[k].numpy()[0].copy() for k in ['positions','battery','obs']}
    clock=n['now'].numpy().copy();ledger=n['ledger_pos'].numpy()[0].copy()
    w.step(wp.full((2,6,2),.2,dtype=wp.float32,device='cpu'),
           wp.zeros((2,6),dtype=wp.int32,device='cpu'))
    assert n['now'].numpy()[0]==clock[0]
    assert n['now'].numpy()[1]>clock[1]
    for k,v in before.items():np.testing.assert_array_equal(b[k].numpy()[0],v)
    np.testing.assert_array_equal(n['ledger_pos'].numpy()[0],ledger)
