"""V406 domain2 full 11-item regression, CPU first / optional Vast CUDA."""
from __future__ import annotations
import numpy as np
import pytest
import torch
import warp as wp
from dataclasses import replace
from pathlib import Path
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386

def world(device='cpu',**kw):
    return make_one_hop_world_v365(envs=1,device=device,seed=44,
        hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=True,**kw)

def prepared_airtime(w):
    keys=('tx_airtime','hello_tx_airtime_us','data_tx_airtime_us','tx_union_airtime_us_v388')
    for key in keys:w.network.data[key].zero_()
    w.network.data['overflow'].zero_()
    w.buffers['step_blocked'].zero_()
    w.buffers['battery'].fill_(10000.)
    w.buffers['battery_comp'].zero_()
    w.network.data['radio_alive'].fill_(1)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d2_04_legacy_radio_sibling_overflow_output_atomic(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('Vast only')
    from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383
    w=world(device=device)
    prepared_airtime(w)
    net=w.network
    actual=wp.full((1,6),17.,dtype=wp.float32,device=device)
    net.data['radio_listen_energy_j'].fill_(19.)
    wp.to_torch(net.data['tx_airtime'])[0,0]=200
    wp.to_torch(net.data['hello_tx_airtime_us'])[0,0]=200
    wp.to_torch(net.data['tx_union_airtime_us_v388'])[0,0]=200
    wp.to_torch(net.data['data_tx_airtime_us'])[0,5]=201
    old_b=w.buffers['battery'].numpy().copy()
    wp.launch(debit_actual_radio_v383,(1,6),inputs=[net.state,net.dims,w.buffers['battery'],
        w.buffers['battery_comp'],w.buffers['step_blocked'],actual,
        1.,float(w.pa_dc_w),.2,.25],device=device)
    assert net.data['overflow'].numpy()[0]!=0
    assert not np.any(actual.numpy())
    assert not np.any(net.data['radio_listen_energy_j'].numpy()[:,:6])
    assert np.array_equal(old_b,w.buffers['battery'].numpy())

@pytest.mark.parametrize('listen',[False,True])
@pytest.mark.parametrize('union,sum_us',[(100,40),(1_100_000,1_200_000)])
def test_d2_05_union_bounds_detect_invalid_even_without_listen(listen,union,sum_us):
    from zhang_xue.gpu.kernels.radio_energy_v383 import validate_radio_energy_v383
    w=world()
    prepared_airtime(w)
    net=w.network
    net.dims.radio_listen_energy=int(listen)
    wp.to_torch(net.data['tx_airtime'])[0,0]=sum_us
    wp.to_torch(net.data['hello_tx_airtime_us'])[0,0]=sum_us
    wp.to_torch(net.data['tx_union_airtime_us_v388'])[0,0]=union
    # Uses dedicated scratch to mirror active V80.
    wp.launch(validate_radio_energy_v383,(1,6),inputs=[
        net.state,net.dims,w.buffers['battery'],w.buffers['step_blocked'],
        w.buffers['step_radio_req_j'],w.buffers['step_listen_req_j'],
        1.,float(w.pa_dc_w),.2,.25],device='cpu')
    assert int(net.data['overflow'].numpy()[0])==1

def test_d2_06_energy_ledger_microjoule_accounting():
    from tests.test_v400_domain2_verified import _ledger_world
    w,b=_ledger_world(5,excess_j=1.e-8)
    out=decompose_step_energy_v386(w,b,.1)
    accounted=sum(out[k] for k in (
        'hello_j','data_j','ack_j','listen_j','unattributed_radio_j'))
    assert abs(out['funded_radio_j']-accounted)<1.e-6
    assert out['unattributed_radio_j']>=0.0

def test_d2_07_penalty_calls_both_use_post_step_blocked():
    from zhang_xue.gpu import mission_v80
    text=Path(mission_v80.__file__).read_text()
    start=text.index("        if p.zhang_reward_no_shield:\n            from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284",text.index('launch_reward_v405(self)'))
    section=text[start:text.index("        if disk_weight > 0:",start)]
    assert section.count('w["post_step_blocked"]')==2
    assert 'w["step_blocked"]' not in section

def test_d2_08_neighbor82_fixed_ack_cannot_underreserve_100mw():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    with pytest.raises(ValueError,match='0.1 W'):
        make_one_hop_world_v365(envs=1,device='cpu',seed=44,
            hello_frame_bytes=82,neighbor82_v377=True,learned_ack_power_v392=False,
            ack_power_w=.5)

def test_d2_09_live_pa_static_ledger_matches_current_tx_power():
    from tests.test_v400_domain2_verified import _ledger_world
    w,b=_ledger_world(100)
    from zhang_xue.gpu.state_v67 import wp
    # D2-09 is legacy/conditional when callers mutate tx power out-of-band.
    # Expected effective PA=(1W - (1W-5*0.06W)*50/100)=0.65W.
    w.network.data['tx_power_current']=wp.full((1,),.06,dtype=wp.float32,device='cpu')
    wp.to_torch(w.network.data['tx_airtime'])[0,0]=100
    wp.to_torch(w.network.data['hello_tx_airtime_us'])[0,0]=100
    wp.to_torch(w.network.data['tx_union_airtime_us_v388'])[0,0]=50
    wp.to_torch(w.network.data['radio_listen_energy_j'])[0,0]=0.1
    wp.to_torch(w.buffers['step_radio_energy_j'])[0,0]=0.100065
    o=decompose_step_energy_v386(w,b,.1)
    assert o['hello_j']==pytest.approx(0.000065,abs=2e-9)
    assert o['unattributed_radio_j']>=0.
    assert o['funded_radio_j']==pytest.approx(
        o['hello_j']+o['data_j']+o['ack_j']+o['listen_j']+o['unattributed_radio_j'],
        abs=2e-7)

def test_d2_10_legacy_v79_rejects_unsupported_preflight_optin():
    from zhang_xue.gpu.mission_v79 import GPUWorldV79Params,WarpParallelMissionV79
    with pytest.raises(ValueError,match='V80 runtime'):
        WarpParallelMissionV79(GPUWorldV79Params(energy_full_step_preflight=True))
    assert world().params.energy_full_step_preflight is True

def test_d2_11_legacy_obstacle_schema_restored():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from zhang_xue.gpu.zhang_obstacle3_v332 import obstacle3_from_world_v332
    legacy=make_one_hop_world_v365(envs=1,seed=44,device='cpu',
        hello_frame_bytes=110,neighbor82_v377=False)
    active=world()
    for w in (legacy,active):
        # Move all rectangles away from all UAVs to test padding semantics,
        # without modifying collision geometry of real episodes.
        shape=w.build_wp.shape
        arr=w.build_wp.numpy()
        arr[:,0]=3000.
        arr[:,1]=3000.
        w.build_wp.assign(arr)
    a=obstacle3_from_world_v332(legacy,learner_device='cpu')
    b=obstacle3_from_world_v332(active,learner_device='cpu')
    assert torch.all(a==0.)
    assert torch.all(b==1.)
