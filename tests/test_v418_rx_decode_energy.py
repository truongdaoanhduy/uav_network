"""Decode-capable RF below CCA still consumes receiver airtime; CCA stays unchanged."""
import pytest
import warp as wp
from tests.test_v408_domain4_p1_critical import network,setval
from zhang_xue.gpu.state_v67 import ST_TX

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('noise,expected',[(1e-13,1000),(4e-13,0)])
def test_receiver_energy_uses_runtime_decode_threshold_without_changing_cca(device,noise,expected):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('requires CUDA')
    n=network(device);n.dims.radio_listen_energy=1
    for key,idx,val in [('state',(0,1),ST_TX),('deadline',(0,1),1_002_000),
        ('rx_interf_last_us',(0,0),1_000_000),('next_hop',(0,1),-1),('gain',(0,1,0),3e-11),('frame_tx_power',(0,1),.1)]:
        setval(n,key,idx,val)
    n.step(duration_us=1000,noise_w=noise,snr_threshold=10.,cca_threshold_w=5e-12)
    assert int(n.data['rx_decoded_airtime_us'].numpy()[0,0])==expected
    assert float(n.data['gain'].numpy()[0,1,0])*.1<5e-12
