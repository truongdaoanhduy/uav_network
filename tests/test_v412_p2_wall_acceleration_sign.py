"""D2-02: wall truncation cannot erase real reversed-direction rotor acceleration."""
import numpy as np
import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_wall_motion_v400 import _move_nominal_force_accel_v400


def test_wall_sign_reversal_increases_rotor_energy_over_same_direction():
    w=make_one_hop_world_v365(envs=2,seed=44,device="cpu",
        hello_frame_bytes=82,neighbor82_v377=True,horizon=12)
    b=w.buffers
    b["battery"].fill_(10000.)
    b["battery_comp"].zero_()
    b["failed"].zero_()
    b["step_blocked"].zero_()
    b["candidates"].zero_()
    b["velocities"].zero_()
    w.network.data["tx_airtime"].zero_()
    pos=wp.to_torch(b["positions"])
    vel=wp.to_torch(b["velocities"])
    cand=wp.to_torch(b["candidates"])
    pos[:,0,0]=1199.
    pos[:,0,1]=500.
    vel[0,0,0]=-5.
    vel[1,0,0]=+1.
    cand[:,0,0]=+3.
    wp.launch(_move_nominal_force_accel_v400,2,inputs=[
        b["positions"],b["velocities"],b["candidates"],b["v_safe"],
        b["pos_xy"],b["pos_prev_xy"],b["battery"],b["battery_comp"],
        w.network.state,b["failed"],b["unsafe_mask"],b["intervention"],
        b["step_blocked"],1.,200.,0.,8.],device="cpu")
    assert np.allclose(b["v_safe"].numpy()[:,0,0],1.,atol=1e-6)
    energy=10000.-b["battery"].numpy()[:,0]
    assert float(energy[0])>float(energy[1])+0.05, energy
