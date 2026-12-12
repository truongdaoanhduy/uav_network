"""The signed battery residual is distinct from nonnegative physical flight."""
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383


def radio_only(envs=16,airtime=1000,battery=1000.):
    w=make_one_hop_world_v365(envs=envs,hello_frame_bytes=82,neighbor82_v377=True)
    b,n=w.buffers,w.network.data
    b['battery'].fill_(battery);b['battery_comp'].zero_();b['step_retired_writeoff_j'].zero_()
    for key in ('tx_airtime','hello_tx_airtime_us'):n[key].fill_(airtime)
    for key in ('data_tx_airtime_us','hello_extra_energy_j','data_extra_energy_j'):n[key].zero_()
    if 'tx_union_airtime_us_v388' in n:n['tx_union_airtime_us_v388'].fill_(airtime)
    before=b['battery'].numpy().astype(np.float64).copy()
    wp.launch(debit_actual_radio_v383,(envs,6),inputs=[w.network.state,w.network.dims,
        b['battery'],b['battery_comp'],b['step_blocked'],b['step_radio_energy_j'],1.,w.pa_dc_w,0.,0.],device='cpu')
    return w,before


def test_real_float32_radio_debit_roundoff_does_not_become_negative_flight():
    w,before=radio_only()
    r=decompose_step_energy_v386(w,before,.1)
    assert r['flight_j'] < -.001 # Signed diagnostic really reproduces old trainer failure.
    physical=r.get('flight_physical_j',r['flight_j'])
    assert physical>=0
    assert physical==0
    assert r['rounding_j']<0
    assert r['drain_j']==pytest.approx(r['funded_radio_j']+r['retired_j']+physical+r['rounding_j'],abs=1e-12)


def test_rounding_bucket_never_hides_a_material_unfunded_debit_on_one_uav():
    w,before=radio_only(envs=1,airtime=3000)
    # Deliberately remove one UAV's real battery payment, while others pay
    # additional flight energy. A team-sum check alone would hide this.
    post=w.buffers['battery'].numpy();post[0,0]=before[0,0];post[0,1:]-=1.
    wp.copy(w.buffers['battery'],wp.array(post,dtype=wp.float32,device='cpu'))
    with pytest.raises(RuntimeError,match='unfunded'):
        decompose_step_energy_v386(w,before,.1,battery_comp_pre=np.zeros_like(before))


@pytest.mark.parametrize('airtime', [3000, 10000])
def test_configured_battery_scale_does_not_lose_radio_or_invent_flight(airtime):
    world, before = radio_only(envs=1, airtime=airtime, battery=220000.)
    post = world.buffers['battery'].numpy()
    assert (post <= before).all()
    r = decompose_step_energy_v386(world, before, .1, battery_comp_pre=np.zeros_like(before))
    assert r['funded_radio_j'] > 0
    assert r['flight_physical_j'] == pytest.approx(0., abs=1e-7)
    assert r['drain_j'] == pytest.approx(
        r['funded_radio_j'] + r['retired_j'] + r['flight_physical_j'] + r['rounding_j'], abs=1e-10)
