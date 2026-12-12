"""Opt-in RX/IDLE radio energy with hardware-profile parameters and real RX airtime."""
from dataclasses import replace
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345


def _tick(w,dest=7):
    e=w.envs
    w.step_radio_power(wp.zeros((e,6,2),dtype=wp.float32,device='cpu'),
                       wp.full((e,6),dest,dtype=wp.int32,device='cpu'),
                       torch.full((e,6),.1),torch.full((e,6),.1))


def test_explicit_nonzero_idle_power_burns_energy_even_without_data():
    off=make_radio_energy_world_v345(envs=2,seed=44,rx_power_w=0.,idle_power_w=0.,enabled=False)
    on=make_radio_energy_world_v345(envs=2,seed=44,rx_power_w=.25,idle_power_w=.20,enabled=True)
    _tick(off,dest=0);_tick(on,dest=0)
    net=on.network.data
    airmac=net['tx_airtime'].numpy()[:,:6]
    rxmac=net['rx_decoded_airtime_us'].numpy()[:,:6]
    assert rxmac.sum()>0, 'HELLO frame decode is RX even under app SILENT'
    assert bool((airmac>=0).all())
    assert int(net['pdr_gcs_offered'].numpy().sum())==0
    assert int(net['stats_control_generated_v312'].numpy().sum())>0
    expected=.2*(1.0-airmac*1e-6)+.05*np.minimum(rxmac*1e-6,np.maximum(0,1.0-airmac*1e-6))
    np.testing.assert_allclose(net['radio_listen_energy_j'].numpy()[:,:6],expected,atol=1e-5,rtol=0)
    before=off.buffers['battery'].numpy().astype(np.float64)-off.buffers['battery_comp'].numpy().astype(np.float64)
    after=on.buffers['battery'].numpy().astype(np.float64)-on.buffers['battery_comp'].numpy().astype(np.float64)
    np.testing.assert_allclose(before-after,expected,atol=3e-4,rtol=0)


def test_receive_activity_is_based_on_successful_phy_frame_decode_only():
    w=make_radio_energy_world_v345(envs=2,seed=44,rx_power_w=.25,idle_power_w=.20,enabled=True)
    # First step senses evidence; subsequent step injects network DATA.
    _tick(w,dest=7);_tick(w,dest=7)
    s=w.network.data
    rx=s['rx_decoded_airtime_us'].numpy()[:,:6]
    assert int(rx.sum())>0
    assert int(s['stats_gcs'].numpy().sum())>0
    expected=.2*(1-s['tx_airtime'].numpy()[:,:6]*1e-6)+.05*np.minimum(rx*1e-6,
                    np.maximum(0.,1-s['tx_airtime'].numpy()[:,:6]*1e-6))
    np.testing.assert_allclose(s['radio_listen_energy_j'].numpy()[:,:6],expected,atol=1e-5,rtol=0)
    assert s['overflow'].numpy().sum()==0


def test_radio_listening_zero_profile_remains_cpu_parity_with_v344():
    w0=make_radio_energy_world_v345(envs=2,seed=44,rx_power_w=0.,idle_power_w=0.,enabled=False)
    w1=make_radio_energy_world_v345(envs=2,seed=44,rx_power_w=0.,idle_power_w=0.,enabled=True)
    for _ in range(3):_tick(w0);_tick(w1)
    for key in ('stats_gcs','stats_peer','stats_e2e','stats_retry','ledger_gen','pdr_gcs_received'):
        np.testing.assert_array_equal(w0.network.data[key].numpy(),w1.network.data[key].numpy())
    for key in ('battery','battery_comp','positions','reward','obs'):
        np.testing.assert_array_equal(w0.buffers[key].numpy(),w1.buffers[key].numpy())
    assert bool((w1.network.data['radio_listen_energy_j'].numpy()==0).all())


def test_radio_listen_profile_rejects_unphysical_parameters_before_world():
    for idle,rx in ((-.1,0),(.2,.1),(.2,-.3),(float('nan'),.3)):
        with pytest.raises(ValueError,match='radio'):
            make_radio_energy_world_v345(envs=1,seed=44,rx_power_w=rx,idle_power_w=idle,enabled=True)
