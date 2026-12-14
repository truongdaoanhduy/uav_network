"""V408 D4-06 grace, D4-16 high-horizon fail-close and D4-17 PA diagnostic."""
import pytest
import numpy as np
import warp as wp
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params
from tests.test_v408_domain4_p1_critical import network,setval,drop_pending

def test_d4_16_high_horizon_rejected_before_int32_timer_alias():
    GPUWorldV79Params(horizon=1980).validate()
    with pytest.raises(ValueError,match='horizon'):
        GPUWorldV79Params(horizon=1999).validate()

def test_d4_06_sent_source_pending_grace_is_bounded():
    n=network()
    for key,idx,val in [
        ('q_type',(0,0,0),0),('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
        ('q_seq',(0,0,0),99),('q_upstream_ttl',(0,0,0),1),
        ('pending_valid',(0,0,0),1),('pending_seq',(0,0,0),99),
        ('pending_dst',(0,0,0),1),('pending_expiry',(0,0,0),10_000_000),
    ]:setval(n,key,idx,val)
    wp.launch(drop_pending,1,[n.state,n.dims],device='cpu')
    assert int(n.data['pending_valid'].numpy()[0,0,0])==2  # bounded ACK grace
    assert int(n.data['pending_expiry'].numpy()[0,0,0])==1_500_000

def test_d4_17_standalone_tx_diagnostic_matches_live_union_energy():
    from scripts.gpu.hello_data_experiment_v338 import _radio_tx_energy_tick
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,device='cpu',neighbor82_v377=True,
        hello_frame_bytes=82,learned_ack_power_v392=True)
    n=w.network.data
    n['tx_power_current'].fill_(.06)
    n['tx_airtime'].zero_()
    n['hello_tx_airtime_us'].zero_()
    n['data_tx_airtime_us'].zero_()
    n['tx_union_airtime_us_v388'].zero_()
    n['hello_extra_energy_j'].zero_()
    n['data_extra_energy_j'].zero_()
    n['ack_extra_energy_j_v392'].zero_()
    for field,value in [
        ('tx_airtime',1000),('hello_tx_airtime_us',400),
        ('data_tx_airtime_us',300),('tx_union_airtime_us_v388',700)]:
        x=n[field].numpy();x[0,0]=value;n[field].assign(x)
    for field,value in [
        ('hello_extra_energy_j',.00008),
        ('data_extra_energy_j',.00010),
        ('ack_extra_energy_j_v392',.00003)]:
        x=n[field].numpy();x[0,0]=value;n[field].assign(x)
    hello,data_ack=_radio_tx_energy_tick(w)
    pa=float(w.pa_dc_w)
    slope=float(w.network.dims.pa_slope)
    static=max(0.,pa-slope*.06)
    expect_hello=pa*400e-6+.00008
    expect_total=pa*1000e-6-static*(1000-700)*1e-6+.00008+.00010+.00003
    assert hello==pytest.approx(expect_hello,abs=2e-7)
    assert hello+data_ack==pytest.approx(expect_total,abs=2e-7)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_d4_17_three_real_neighbor82_steps_match_funded_radio_tx(device):
    if device.startswith('cuda') and not wp.is_cuda_available():
        pytest.skip('Vast CUDA only')
    import torch
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    from scripts.gpu.hello_data_experiment_v338 import _radio_tx_energy_tick
    w=make_one_hop_world_v365(envs=1,seed=44,device=device,
        neighbor82_v377=True,hello_frame_bytes=82,learned_ack_power_v392=True)
    xy=wp.zeros((1,6,2),dtype=wp.float32,device=device)
    dest=wp.zeros((1,6),dtype=wp.int32,device=device)
    watts=torch.full((1,6),.075,device=device,dtype=torch.float32)
    for i in range(3):
        w.step_radio_power(xy,dest,watts,watts,ack_power_w=watts)
        hello_j,dataack_j=_radio_tx_energy_tick(w)
        paid=float(w.buffers['step_radio_energy_j'].numpy().sum())
        listen=float(w.network.data['radio_listen_energy_j'].numpy()[:,:6].sum())
        assert int(w.network.data['overflow'].numpy()[0])==0
        assert hello_j>=0.0 and dataack_j>=0.0
        assert hello_j+dataack_j==pytest.approx(paid-listen,abs=1e-5)
