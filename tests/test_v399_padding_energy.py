"""Propulsion uses accepted displacement when the outer padding clips motion."""
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_no_shield_v284 import (
    _move_nominal_force_v284, _move_nominal_force_accel_v393,
)
from zhang_xue.mobility.rotary_energy import (
    zeng_propulsion_power_w, zeng_propulsion_power_with_accel_w,
)


@pytest.mark.parametrize('accel', [False, True])
@pytest.mark.parametrize('start,speed', [(1200.0, 0.0), (1190.0, 10.0), (500.0, 40.0)])
def test_padding_energy_uses_accepted_speed(accel, start, speed):
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    b = w.buffers
    pos = b['positions'].numpy().copy()
    pos[0, 0, :2] = [start, 500.0]
    b['positions'].assign(pos)
    b['velocities'].zero_()
    b['candidates'].zero_()
    cand = b['candidates'].numpy().copy()
    cand[0, 0, 0] = 40.0
    b['candidates'].assign(cand)
    b['battery'].fill_(10000.0)
    b['battery_comp'].zero_()
    b['failed'].zero_()
    b['step_blocked'].zero_()
    w.network.data['tx_airtime'].zero_()
    kernel = _move_nominal_force_accel_v393 if accel else _move_nominal_force_v284
    wp.launch(kernel, 1, inputs=[
        b['positions'], b['velocities'], b['candidates'], b['v_safe'],
        b['pos_xy'], b['pos_prev_xy'], b['battery'], b['battery_comp'], w.network.state,
        b['failed'], b['unsafe_mask'], b['intervention'], b['step_blocked'], 1.0, 200.0, 0.0,
    ], device='cpu')
    debit = 10000.0 - float(b['battery'].numpy()[0, 0]) + float(b['battery_comp'].numpy()[0, 0])
    power = (zeng_propulsion_power_with_accel_w((0.0, 0.0), (speed, 0.0))
             if accel else zeng_propulsion_power_w(speed))
    assert debit == pytest.approx(power + 15.0, abs=0.001)
    assert b['positions'].numpy()[0, 0, 0] == min(start + 40.0, 1200.0)
