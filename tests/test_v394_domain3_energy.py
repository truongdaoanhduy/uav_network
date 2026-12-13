"""Domain 3 CPU RED/GREEN verification for RF PA, ACK, preflight & blackout."""
import math
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX_ACK,ST_TX,ST_IDLE,NEVER_US
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383
from zhang_xue.gpu.kernels.frame_rf_v383 import _v337_main_tx_w
from zhang_xue.gpu.kernels.mac_v67 import _sum_interf_v67
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384


def _net(mode='dsdv'):
    return WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
            routing_profile=mode,source_multichannel=(mode!='legacy'))


def _debit(n,battery=100.,comp=0.,tx_us=100000,extra=0.,slope=5.,
           ack_power=.3,base_power=.1,pa_base=1.,listening=False):
    n.dims.pa_slope=slope
    n.dims.ack_tx_power_w=ack_power
    n.dims.radio_listen_energy=int(listening)
    d=n.data;d['tx_airtime'].zero_();d['hello_tx_airtime_us'].zero_()
    d['data_tx_airtime_us'].zero_();d['ack_extra_energy_j_v392'].zero_()
    d['hello_extra_energy_j'].zero_();d['data_extra_energy_j'].zero_()
    d['tx_airtime'].numpy()[0,0]=tx_us
    # A positive mode-2 TX necessarily occupies the union airtime window.
    d['tx_union_airtime_us_v388'].zero_()
    d['tx_union_airtime_us_v388'].numpy()[0,0]=tx_us
    d['tx_power_current'].numpy()[0]=base_power
    if extra!=0.:
        n.dims.ack_power_control_v392=1
        d['ack_extra_energy_j_v392'].numpy()[0,0]=extra
    b=wp.full((1,2),battery,dtype=wp.float32,device='cpu')
    c=wp.full((1,2),comp,dtype=wp.float32,device='cpu')
    blocked=wp.zeros(1,dtype=wp.uint8,device='cpu')
    paid=wp.zeros((1,2),dtype=wp.float32,device='cpu')
    wp.launch(debit_actual_radio_v383,(1,2),inputs=[n.state,n.dims,b,c,blocked,paid,1.,pa_base,0.,0.],device='cpu')
    return float(paid.numpy()[0,0]),float(b.numpy()[0,0]),int(d['overflow'].numpy()[0])


def test_d3_06_pa_slope_configurable_not_hardcoded():
    for slope in (1.,5.,7.):
        n=_net()
        actual,_,overflow=_debit(n,slope=slope)
        assert actual==pytest.approx(.1+(.3-.1)*slope*.1,abs=3e-7)
        assert overflow==0


def test_d3_12_kahan_effective_available_energy_caps_actual():
    n=_net()
    paid,remaining,overflow=_debit(n,battery=.08,comp=.03,tx_us=100000,
                                   slope=5.,ack_power=.1,pa_base=1.)
    assert paid==pytest.approx(.05,abs=1e-7)
    assert remaining==pytest.approx(0.,abs=1e-7)
    assert overflow==0


def test_d3_19_tiny_negative_pa_delta_not_fatal_but_large_is():
    for extra,expected in [(-1e-9,0),(-1e-4,1)]:
        n=_net()
        paid,remaining,overflow=_debit(n,battery=10.,tx_us=0,pa_base=0.,extra=extra)
        assert overflow==expected
        if expected==0:assert paid==0.


@wp.kernel
def _probe_latched_legacy_ack(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32)):
    s.state[0,0]=wp.int8(ST_TX_ACK)
    s.frame_tx_power[0,0]=.4
    out[0]=_v337_main_tx_w(s.frame_tx_power,s.state,d,0,0,.1)


def test_d3_05_legacy_ack_uses_frame_snapshot():
    n=_net('legacy')
    out=wp.zeros(1,dtype=wp.float32,device='cpu')
    wp.launch(_probe_latched_legacy_ack,1,[n.state,n.dims,out],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.4)


@wp.kernel
def _probe_ack_channel(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.float32)):
    # ACK locked from 0 -> 2 on channel 6, interferer 1 main on channel 6.
    s.rx_lock_direct_ack[0,2]=wp.uint8(1)
    s.dsdv_purge_due[0,0+2*d.n_radio]=1
    s.dsdv_purge_due[0,0+3*d.n_radio]=6
    s.dsdv_purge_due[0,1+2*d.n_radio]=6
    s.state[0,1]=wp.int8(ST_TX)
    s.frame_tx_power[0,1]=.2
    s.gain[0,1,2]=.005
    out[0]=_sum_interf_v67(s.direct_ack_end,s.direct_ack_power_v392,s.dsdv_purge_due,s.frame_tx_power,s.gain,s.now,s.radio_alive,s.rx_lock_direct_ack,s.state,d,0,2,0,.1)


def test_d3_17_direct_ack_lock_uses_ack_not_main_channel():
    n=_net()
    out=wp.zeros(1,dtype=wp.float32,device='cpu')
    wp.launch(_probe_ack_channel,1,[n.state,n.dims,out],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.001,rel=1e-6)


def test_d3_19_tx_power_must_stay_fixed_within_billing_window():
    n=_net()
    failed=wp.zeros(1,dtype=wp.uint8,device='cpu')
    baseline=wp.zeros(1,dtype=wp.int32,device='cpu')
    n.step(duration_us=40,max_events=10000,tx_power_w=.1,failed=failed,
           event_budget_baseline=baseline,clear_accumulators=True)
    before=n.data['now'].numpy().copy()
    with pytest.raises(ValueError,match='one billing window'):
        n.step(duration_us=40,max_events=10000,tx_power_w=.5,failed=failed,
               event_budget_baseline=baseline,clear_accumulators=False)
    np.testing.assert_array_equal(n.data['now'].numpy(),before)
    n.step(duration_us=40,max_events=10000,tx_power_w=.5,failed=failed,
           event_budget_baseline=baseline,clear_accumulators=True)


def test_d3_18_radio_reserve_covers_concurrent_ack_and_rx():
    from dataclasses import replace
    from pathlib import Path
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from scripts.gpu.hello_data_experiment_v338 import make_world_params
    base=make_world_params(envs=1,steps=12,seed=44)
    a=replace(base,energy_full_step_preflight=True,radio_listen_energy_v345=True,
              radio_rx_power_w_v345=10.0,pa_static_w=0.,pa_slope=1.,
              data_power_control_v343=True,hello_power_control_v337=True)
    w=WarpParallelMissionV80(a)
    from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP
    radio_n=w.network.radio_n
    max_w=max(.5 if (a.hello_power_control_v337 or a.data_power_control_v343) else a.tx_power_w,a.ack_power_w_v373)
    bound=max(max_w,10.0)+min(radio_n-1,SOURCE_PHY_ACK_CAP)*max_w
    from zhang_xue.mobility.rotary_energy import steady_full_step_reserve_j
    expected=steady_full_step_reserve_j(a.v_max_mps,a.dt_s,max_w,radio_power_w=bound)*1.00001
    assert w.full_step_reserve_j>=expected-1e-4
