"""W4-C02 energy provenance: honor actual radio debit at depletion per UAV."""
import numpy as np
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386


def test_clamped_radio_receives_no_virtual_joules_from_propulsion():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network.data
    n['tx_airtime'].fill_(400000)
    n['hello_tx_airtime_us'].fill_(400000)
    n['data_tx_airtime_us'].zero_()
    n['hello_extra_energy_j'].zero_()
    n['data_extra_energy_j'].zero_()
    n['radio_listen_energy_j'].fill_(.005)
    w.buffers['step_radio_energy_j'].fill_(.010)
    w.buffers['step_retired_writeoff_j'].zero_()
    battery_pre=w.buffers['battery'].numpy().astype(np.float64)
    post=(battery_pre-.050).astype('float32')
    wp.copy(w.buffers['battery'],wp.array(post,dtype=wp.float32,device='cpu'))
    led=decompose_step_energy_v386(w,battery_pre,.1)
    assert led['radio_per_uav'].shape==(1,6)
    np.testing.assert_allclose(led['radio_per_uav'],.010,atol=1e-6)
    np.testing.assert_allclose(led['listen_j'],6*.005,atol=1e-6)
    np.testing.assert_allclose(led['hello_j'],6*.005,atol=1e-5)
    np.testing.assert_allclose(led['data_j'],0,atol=1e-6)
    assert led['flight_j']>=0
    np.testing.assert_allclose(led['drain_j'],led['flight_j']+led['funded_radio_j']+led['retired_j'],atol=1e-3)
