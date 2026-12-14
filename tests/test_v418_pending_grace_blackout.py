"""A dropped DATA's bounded ACK grace must not be renewed by RF blackout."""
import pytest
import warp as wp
from tests.test_v408_domain4_p1_critical import network,setval,drop_pending
from zhang_xue.gpu.state_v67 import PKT_DATA

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('dropped',[False,True])
def test_blackout_extends_live_custody_but_never_dropped_ack_grace(device,dropped):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('requires CUDA')
    n=network(device)
    for key,idx,value in [
        ('q_type',(0,0,0),PKT_DATA),('q_src',(0,0,0),0),('q_dst',(0,0,0),1),
        ('q_seq',(0,0,0),99),('q_upstream_ttl',(0,0,0),1),
        ('pending_valid',(0,0,0),1),('pending_seq',(0,0,0),99),
        ('pending_dst',(0,0,0),1),('pending_expiry',(0,0,0),10_000_000),
        ('radio_in_blackout_v396',(0,0),1)]:
        setval(n,key,idx,value)
    if dropped:
        wp.launch(drop_pending,1,[n.state,n.dims],device=device)
    for tick in range(6):
        n.step(duration_us=100_000)
        expected=1_500_000 if dropped else 10_000_000+(tick+1)*100_000
        assert int(n.data['pending_expiry'].numpy()[0,0,0])==expected
    if dropped:
        assert expected<int(n.data['now'].numpy()[0])
