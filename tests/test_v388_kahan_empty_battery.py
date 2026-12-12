"""Exact half-ULP exhaustion can leave nonzero Kahan debt after clamping."""
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.zhang_no_shield_v284 import _move_nominal_force_v284
from zhang_xue.gpu.kernels.mission_v79_kernels import _move_v79
from zhang_xue.gpu.kernels.mission_v80_shield import _move_v80_open
from zhang_xue.gpu.kernels.radio_listen_v345 import apply_radio_listen_energy_v345

@pytest.mark.parametrize('kind',['nominal','v79','v80','listen'])
def test_clamped_empty_battery_has_zero_compensation(kind):
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    b,n=w.buffers,w.network
    b['battery'].fill_(2.**(-27 if kind=='listen' else -17));b['battery_comp'].zero_()
    n.data['radio_alive'].fill_(1);n.data['tx_airtime'].fill_(0 if kind=='listen' else 10)
    n.data['rx_decoded_airtime_us'].zero_()
    if kind=='listen':
        kernel=apply_radio_listen_energy_v345;dim=(1,6)
        args=[n.state,b['battery'],b['battery_comp'],b['step_blocked'],1.,.2,.25]
    elif kind=='nominal':
        kernel=_move_nominal_force_v284;dim=1
        args=[b['positions'],b['velocities'],b['candidates'],b['v_safe'],b['pos_xy'],b['pos_prev_xy'],b['battery'],b['battery_comp'],n.state,b['failed'],b['unsafe_mask'],b['intervention'],b['step_blocked'],1.,200.,1.]
    else:
        args=[b['positions'],b['velocities'],b['candidates'],b['v_safe'],b['pos_xy'],b['battery'],b['battery_comp'],w.build_wp,len(w.buildings),w.b_stride,n.state,b['failed'],b['safety_reason'],b['unsafe_mask'],b['intervention']]
        if kind=='v79':kernel=_move_v79;args += [40.,8.,50.,1.]
        else:kernel=_move_v80_open;args += [1.,40.,8.,50.,1.,0,b['step_blocked']]
        dim=1
    wp.launch(kernel,dim,inputs=args,device='cpu')
    assert not b['battery'].numpy().any()
    assert not b['battery_comp'].numpy().any(),(kind,b['battery_comp'].numpy())

from zhang_xue.gpu.kernels.battery_debit_v388 import debit_battery_v388

@wp.kernel
def _repeat_debit(b:wp.array2d(dtype=wp.float32),c:wp.array2d(dtype=wp.float32),cost:float):
    for _ in range(1000):
        debit_battery_v388(b,c,0,0,cost)

@pytest.mark.parametrize('start,cost,remaining',[(1000.,.001,999.),(0.,.001,0.)])
def test_repeated_debit_preserves_small_funded_costs(start,cost,remaining):
    b=wp.full((1,1),start,dtype=wp.float32,device='cpu')
    c=wp.full((1,1),.125 if start==0. else 0.,dtype=wp.float32,device='cpu')
    wp.launch(_repeat_debit,1,inputs=[b,c,cost],device='cpu')
    assert float(b.numpy()[0,0])==pytest.approx(remaining,abs=1e-5)
    if remaining==0.:assert float(c.numpy()[0,0])==0.
