"""G09 independent battery conservation oracle over live V357 MATD3 radio world.

Use the actual PHY/MAC airtimes and executed speed (not requested XY action).
Account separately for Zeng steady flight+avionics, baseline TX DC, power
snapshots HELLO/DATA corrections and RX/IDLE. Compare in float64 against
Kahan-restored battery. No mocking source packet events.
"""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from zhang_xue.mobility.rotary_energy import zeng_propulsion_power_w,rf_pa_dc_power_w


def _energy_balance(world, action, recipient, hello, data):
    batt=world.buffers['battery']
    corr=world.buffers['battery_comp']
    before=batt.numpy().astype(np.float64)-corr.numpy().astype(np.float64)
    world.step_radio_power(wp.from_torch(action.contiguous()),
                           wp.from_torch(recipient.contiguous()),hello,data)
    after=batt.numpy().astype(np.float64)-corr.numpy().astype(np.float64)
    net=world.network.data
    assert not net['overflow'].numpy().any()
    vel=world.buffers['velocities'].numpy().astype(np.float64)
    tx=net['tx_airtime'].numpy()[:,:6].astype(np.float64)*1e-6
    dhello=net['hello_extra_energy_j'].numpy()[:,:6].astype(np.float64)
    ddata=net['data_extra_energy_j'].numpy()[:,:6].astype(np.float64)
    listen=net['radio_listen_energy_j'].numpy()[:,:6].astype(np.float64)
    base=np.array([[zeng_propulsion_power_w(float(np.linalg.norm(v)))+15.0
                    for v in world_vel] for world_vel in vel[:,:6,:]])
    txdc=rf_pa_dc_power_w(.1)*tx
    expected=base+txdc+dhello+ddata+listen
    np.testing.assert_allclose(before-after,expected,rtol=0,atol=2.5e-3)
    # A single radio cannot spend >1 second simultaneously TX/RX/IDLE.
    assert np.all(tx>=0) and np.all(tx<=1.+1e-8)
    assert np.all(listen>=0)
    return before-after,expected


@pytest.mark.parametrize('hello,data,listen_enabled',[
    (.025,.5,False),(.5,.025,True),(.1,.1,True),(.5,.5,True)])
def test_independent_zeng_pa_idle_rx_energy_conservation_live_world(hello,data,listen_enabled):
    world=make_radio_energy_world_v345(envs=2,seed=44,enabled=listen_enabled,
                                        idle_power_w=.2 if listen_enabled else 0.,
                                        rx_power_w=.25 if listen_enabled else 0.)
    rng=np.random.default_rng(20261208)
    for tick in range(4):
        xy=torch.tensor(rng.uniform(-.9,.9,size=(2,6,2)),dtype=torch.float32)
        dest=torch.full((2,6),7 if tick>0 else 0,dtype=torch.int32)
        power_h=torch.full((2,6),hello,dtype=torch.float32)
        power_d=torch.full((2,6),data,dtype=torch.float32)
        _energy_balance(world,xy,dest,power_h,power_d)
    assert world.buffers['battery'].numpy().min()>0


def test_battery_floor_and_no_radio_for_fully_retired_low_budget_uav():
    world=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,idle_power_w=.2,rx_power_w=.25)
    # Below conservative reserve: no TX, no movement, no sensing; still obey
    # monotonic battery and finite energy state of the other five UAVs.
    pos0=world.buffers['positions'].numpy()[0,0].copy()
    wp.to_torch(world.buffers['battery'])[0,0]=10.0
    wp.to_torch(world.buffers['battery_comp'])[0,0]=0.0
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.5)
    world.step_radio_power(xy,dest,p,p)
    assert float(world.buffers['battery'].numpy()[0,0])==0.
    assert int(world.network.data['radio_alive'].numpy()[0,0])==0
    assert int(world.network.data['tx_airtime'].numpy()[0,0])==0
    assert float(world.network.data['radio_listen_energy_j'].numpy()[0,0])==0.
    np.testing.assert_array_equal(world.buffers['positions'].numpy()[0,0],pos0)
    assert not world.network.data['overflow'].numpy().any()


def test_supported_high_rx_idle_power_requires_complete_tick_preflight_reserve():
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
    # The public V345 profile validator permits any finite rx>=idle>=0.
    # A higher-power radio (12W RX, 10W idle) must not silently retain the
    # base 3W RF TX reserve: a 40m/s flight + RX could exhaust the battery.
    idle,rx=10.,12.
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=True,
                                     idle_power_w=idle,rx_power_w=rx)
    base=steady_full_step_reserve_j(w.params.v_max_mps,1.,.5)
    necessary=base+max(0.,rx-rf_pa_dc_power_w(.5))
    assert float(w.full_step_reserve_j)>=necessary-1e-5
    # With battery above the obsolete reserve but below the new RX-aware
    # reserve, the UAV should be muted for a complete MAC tick.
    wp.to_torch(w.buffers['battery'])[0,0]=base+1.
    a=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    d=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.5)
    w.step_radio_power(a,d,p,p)
    assert int(w.network.data['radio_alive'].numpy()[0,0])==0
    assert int(w.network.data['tx_airtime'].numpy()[0,0])==0


@pytest.mark.parametrize('enabled,idle,rx',[(False,0.,0.),(True,0.,0.),(True,.2,.25),(True,1.,3.)])
def test_rx_below_max_tx_does_not_change_conservative_reserve(enabled,idle,rx):
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
    w=make_radio_energy_world_v345(envs=1,seed=44,enabled=enabled,
                                     idle_power_w=idle,rx_power_w=rx)
    # D5-17: all supported low-RX profiles share the same bound, including
    # eight concurrent ACK sidecars and the documented FP32 safety margin.
    # This is a preflight bound, not the actual energy debit checked above.
    assert w.network.dims.route_mode == 2
    expected=(steady_full_step_reserve_j(w.params.v_max_mps,w.params.dt_s,.5)
              + 8 * rf_pa_dc_power_w(.5) * w.params.dt_s) * 1.00001
    assert w.full_step_reserve_j==pytest.approx(expected,rel=1e-12)
