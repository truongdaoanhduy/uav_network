"""V343 frame-accurate DATA power, PHY+MAC interference, ACK and battery debit."""
import numpy as np
import pytest
import torch
import warp as wp
from scripts.gpu.data_power_world_v343 import make_data_power_world_v343


def _step_world(world,hello_w=.1,data_w=.1,dest=7):
    e=world.envs
    xy=wp.zeros((e,6,2),dtype=wp.float32,device='cpu')
    dest_arr=wp.full((e,6),dest,dtype=wp.int32,device='cpu')
    hello=torch.full((e,6),hello_w,dtype=torch.float32)
    data=torch.full((e,6),data_w,dtype=torch.float32)
    world.step_radio_power(xy,dest_arr,hello,data)


def test_data_power_25_100_500mw_is_applied_to_real_data_frames_only():
    controls={}
    for w in (.025,.1,.5):
        world=make_data_power_world_v343(envs=2,seed=44)
        for _ in range(4):_step_world(world,data_w=w)
        net=world.network.data
        controls[w]={
            'gcs':int(net['stats_gcs'].numpy().sum()),
            'last_frame_power':net['frame_tx_power'].numpy().copy(),
            'energy':net['data_extra_energy_j'].numpy()[:,:6].copy(),
            'air':net['data_tx_airtime_us'].numpy()[:,:6].copy(),
            'overflow':net['overflow'].numpy().copy(),
        }
        assert controls[w]['gcs']>0
        assert not controls[w]['overflow'].any()
        np.testing.assert_allclose(controls[w]['energy'],
            (w-.1)/.2*controls[w]['air']*1e-6,rtol=1e-5,atol=5e-9)
        assert int(controls[w]['air'].sum())>0
    assert np.any(controls[.025]['energy']<0)
    assert np.all(controls[.1]['energy']==0)
    assert np.any(controls[.5]['energy']>0)


def test_only_data_uses_learned_power_hello_and_silent_do_not_charge_data_delta():
    world=make_data_power_world_v343(envs=2,seed=44)
    _step_world(world,hello_w=.5,data_w=.5,dest=0)
    net=world.network.data
    assert int(net['data_tx_airtime_us'].numpy().sum())==0
    assert float(net['data_extra_energy_j'].numpy().sum())==0.
    assert int(net['hello_tx_airtime_us'].numpy().sum())>0
    assert float(net['hello_extra_energy_j'].numpy().sum())>0.


def test_data_power_changing_between_steps_does_not_change_frozen_hello_or_ack():
    world=make_data_power_world_v343(envs=1,seed=44)
    for d in (.025,.5,.025,.5):_step_world(world,hello_w=.1,data_w=d)
    net=world.network.data
    assert float(net['hello_extra_energy_j'].numpy()[:,:6].sum())==pytest.approx(0.,abs=1e-8)
    assert int(net['stats_e2e'].numpy().sum())>0
    assert not net['overflow'].numpy().any()


def test_per_node_data_power_is_not_broadcast_as_peer_ground_truth():
    world=make_data_power_world_v343(envs=1,seed=44)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    hello=torch.full((1,6),.1)
    data=torch.tensor([[.025,.5,.025,.5,.025,.5]],dtype=torch.float32)
    world.step_radio_power(xy,dest,hello,data)
    np.testing.assert_allclose(world.network.data['data_power_setting'].numpy()[0,:6],data.numpy()[0])
    assert world.network.dims.data_power_control==1
    assert not world.network.data['overflow'].numpy().any()


def test_data_power_invalid_values_rejected_before_mutating_world():
    world=make_data_power_world_v343(envs=1,seed=44)
    t=world.network.data['now'].numpy().copy()
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.1)
    with pytest.raises(ValueError,match='DATA power'):
        world.step_radio_power(xy,dest,p,torch.full((1,6),.51))
    np.testing.assert_array_equal(t,world.network.data['now'].numpy())


def test_real_mac_single_data_frame_latches_power_then_source_ack_stays_100mw():
    # This helper creates one *real* UavNetSim-derived DATA queue, source
    # decoding path and PHY ACK, not a synthetic received-power multiplier.
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from test_v337_tx_packet_power_audit import _network_for_data, _copy_cell
    from zhang_xue.gpu.state_v67 import ST_TX, ST_TX_ACK,NEVER_US
    network=_network_for_data()
    network.dims.data_power_control=1
    _copy_cell(network,'data_power_setting',(0,0),.025)
    data_p=[];ack_p=[];data_air=0;data_extra=0.;acked=False
    switched=False
    for _ in range(90):
        network.step(duration_us=40,max_events=10000)
        state=network.data['state'].numpy()[0]
        nh=network.data['next_hop'].numpy()[0]
        p=network.data['frame_tx_power'].numpy()[0]
        if int(state[0])==ST_TX and int(nh[0])==1:
            data_p.append(float(p[0]))
            if not switched:
                # Change policy *during* this active frame: its power cannot
                # change, but the next fresh DATA TX can resnapshot 500mW.
                _copy_cell(network,'data_power_setting',(0,0),.5)
                switched=True
        if int(state[1])==ST_TX_ACK:
            ack_p.append(float(p[1]))
        now=int(network.data['now'].numpy()[0])
        ends=network.data['direct_ack_end'].numpy()[0]
        acked|=bool(np.any((ends>now)&(ends<NEVER_US)))
        data_air+=int(network.data['data_tx_airtime_us'].numpy()[0,:].sum())
        data_extra+=float(network.data['data_extra_energy_j'].numpy()[0,:].sum())
    assert switched and data_p
    assert all(x==pytest.approx(.025,abs=1e-7) for x in data_p)
    assert all(x==pytest.approx(.1,abs=1e-7) for x in ack_p)
    assert acked
    assert data_air==312
    assert data_extra==pytest.approx((.025-.1)/.2*312e-6,abs=1e-10)
    assert int(network.data['stats_gcs'].numpy()[0])==1
    assert not int(network.data['overflow'].numpy()[0])


def test_real_warp_data_power_battery_kahan_and_100mw_baseline_parity():
    low=make_data_power_world_v343(envs=2,seed=44)
    high=make_data_power_world_v343(envs=2,seed=44)
    baseline=make_data_power_world_v343(envs=2,seed=44)
    radio_low=np.zeros((2,6),np.float64);radio_high=np.zeros((2,6),np.float64)
    for _ in range(3):
        _step_world(low,data_w=.1)
        _step_world(high,data_w=.5)
        _step_world(baseline,data_w=.1)
        radio_low+=low.buffers['step_radio_energy_j'].numpy().astype(np.float64)
        radio_high+=high.buffers['step_radio_energy_j'].numpy().astype(np.float64)
    for name in ('stats_gcs','stats_e2e'):
        np.testing.assert_array_equal(low.network.data[name].numpy(),high.network.data[name].numpy())
    for name in ('positions','reward'):
        np.testing.assert_array_equal(low.buffers[name].numpy(),high.buffers[name].numpy())
    # Equal-power baseline parity is a separate control. Different DATA power
    # changes local battery AND HELLO reception ages via real MAC timing.
    np.testing.assert_array_equal(low.buffers['obs'].numpy(),baseline.buffers['obs'].numpy())
    allowed={4,*[514+rank*7+5 for rank in range(5)]}
    unchanged=[i for i in range(549) if i not in allowed]
    np.testing.assert_array_equal(low.buffers['obs'].numpy()[...,unchanged],high.buffers['obs'].numpy()[...,unchanged])
    from zhang_xue.gpu.state_v67 import ROUTE_TTL_US
    for world in (low,high):
        obs=world.buffers['obs'].numpy();net=world.network.data
        now=net['now'].numpy();rx=net['hello_rx_at_us'].numpy();pose=net['hello_rx_pose'].numpy()
        pos=world.buffers['positions'].numpy()
        np.testing.assert_allclose(obs[...,4],world.buffers['battery'].numpy()/world.params.e_max_j,rtol=0,atol=6e-8)
        for e in range(2):
            for u in range(6):
                peers=[j for j in range(rx.shape[2]) if j!=u and 0<=rx[e,u,j]<=now[e] and now[e]-rx[e,u,j]<ROUTE_TTL_US]
                peers.sort(key=lambda j:(float(np.square(pose[e,u,j,:2]-pos[e,u,:2]).sum()),j))
                for rank in range(5):
                    expected=min(1.,float(now[e]-rx[e,u,peers[rank]])/ROUTE_TTL_US) if rank<len(peers) else 1.
                    assert obs[e,u,514+rank*7+5]==pytest.approx(expected,abs=6e-8)
    # Widen BOTH operands before subtracting the Kahan compensator.
    low_j=low.buffers['battery'].numpy().astype(np.float64)-low.buffers['battery_comp'].numpy().astype(np.float64)
    high_j=high.buffers['battery'].numpy().astype(np.float64)-high.buffers['battery_comp'].numpy().astype(np.float64)
    assert bool((low_j>=high_j).all())
    np.testing.assert_allclose(low_j-high_j,radio_high-radio_low,rtol=0,atol=5e-5)


def test_data_power_changes_actual_weak_channel_decoding_with_real_mac_ack():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from test_v337_tx_packet_power_audit import _network_for_data, _copy_cell
    decode={}
    for power in (.025,.5):
        net=_network_for_data()
        net.dims.data_power_control=1
        net.set_channel_gain(np.array([[[0.,3e-11],[3e-11,0.]]],dtype=np.float32))
        _copy_cell(net,'data_power_setting',(0,0),power)
        air=0
        for _ in range(120):
            net.step(duration_us=40,max_events=10000)
            air+=int(net.data['data_tx_airtime_us'].numpy()[0].sum())
        decode[power]=(int(net.data['stats_gcs'].numpy()[0]),
                       int(net.data['source_direct_ack_phy_ok'].numpy()[0]),air)
        assert net.data['overflow'].numpy()[0]==0
    assert decode[.025][0]==0, 'Weak low-power DATA should fail RF decoding'
    assert decode[.5][0]==1, 'High-power DATA must decode with the same receiver'
    assert decode[.5][1]>=1, 'Independent fixed-power ACK should decode'
    assert decode[.025][2]>0 and decode[.5][2]>0
