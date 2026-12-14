"""Owner-selected source parity: self direct-ACK is excluded from CCA."""
import pytest
import warp as wp
from tests.test_v408_domain4_p1_critical import network,setval
from tests.test_v402_domain4_verified import busy
from zhang_xue.gpu.state_v67 import ST_TX

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('kind,expected',[('self_ack',0),('other_ack',1),('self_data',1)])
def test_cca_excludes_only_own_direct_phy_ack_like_upstream(device,kind,expected):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('requires CUDA')
    n=network(device)
    if kind=='self_data':setval(n,'state',(0,0),ST_TX)
    else:
        sender=0 if kind=='self_ack' else 1
        setval(n,'direct_ack_end',(0,sender),1_000_120)
        setval(n,'direct_ack_power_v392',(0,sender),.1)
        setval(n,'gain',(0,sender,0),1e-3)
    result=wp.zeros(1,dtype=wp.int32,device=device)
    wp.launch(busy,1,[n.state,n.dims,result],device=device)
    assert int(result.numpy()[0])==expected
