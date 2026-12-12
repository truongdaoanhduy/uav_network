"""Exact ACK fallback power, legitimate debit split and no hidden negative flight."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386


def test_ack_zero_means_inherit_radio_baseline_no_hello_overshare():
    world=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n=world.network.data
    n['tx_airtime'].fill_(200_000)
    n['hello_tx_airtime_us'].fill_(100_000)
    n['data_tx_airtime_us'].zero_()
    n['hello_extra_energy_j'].zero_();n['data_extra_energy_j'].zero_()
    n['radio_listen_energy_j'].zero_()
    radio=.2*world.pa_dc_w
    world.buffers['step_radio_energy_j'].fill_(radio)
    world.buffers['step_retired_writeoff_j'].zero_()
    before=world.buffers['battery'].numpy().astype('float64')
    wp.copy(world.buffers['battery'],wp.array((before-.6).astype('float32'),dtype=wp.float32,device='cpu'))
    ledger=decompose_step_energy_v386(world,before,ack_power_w=0.)
    np.testing.assert_allclose(ledger['hello_j'],6*.1*world.pa_dc_w,atol=.0001)
    np.testing.assert_allclose(ledger['ack_j'],6*.1*world.pa_dc_w,atol=.0001)
    np.testing.assert_allclose(ledger['flight_j'],ledger['drain_j']-ledger['funded_radio_j'],atol=.001)


def test_small_negative_propulsion_is_not_silently_clamped_to_zero():
    world=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n=world.network.data
    n['tx_airtime'].fill_(1000)
    n['hello_tx_airtime_us'].fill_(1000)
    n['data_tx_airtime_us'].zero_()
    n['hello_extra_energy_j'].zero_();n['data_extra_energy_j'].zero_()
    n['radio_listen_energy_j'].zero_()
    world.buffers['step_radio_energy_j'].fill_(.001)
    world.buffers['step_retired_writeoff_j'].zero_()
    before=world.buffers['battery'].numpy().astype('float64')
    # Drift below previously allowed +/-2e-3 must be exposed as signed,
    # not disguised as free propulsion and a false perfect conservation.
    wp.copy(world.buffers['battery'],wp.array((before-.0008).astype('float32'),dtype=wp.float32,device='cpu'))
    out=decompose_step_energy_v386(world,before,.1)
    assert out['flight_j']<0, out
