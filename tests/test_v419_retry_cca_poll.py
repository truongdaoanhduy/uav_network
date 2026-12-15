"""A busy retry waits one slot; fresh frames still wait feed admission first."""
import numpy as np
import pytest
import warp as wp
from tests.test_v415_source_cca_poll import network,setval,arm
from zhang_xue.gpu.state_v67 import ST_IDLE,ST_TX,NEVER_US,PKT_DATA

def retry_network(device,retries,admitted,busy):
    n=network(device);t=1_000_000
    setval(n,"hello_pending",(0,0),0)
    setval(n,"gain",(0,0,1),1.e-3)
    for key,value in [("q_count",1),("active_slot",0),("retries",retries),
                      ("frozen",1),("state",ST_IDLE)]:
        setval(n,key,(0,0),value)
    for key,value in [("q_used",1),("q_order",0),("q_type",PKT_DATA),
          ("q_pid",777),("q_src",0),("q_dst",1),("q_seq",1),
          ("q_arrival",t-100),("q_expiry",t+1_000_000)]:
        setval(n,key,(0,0,0),value)
    setval(n,"backoff_rem",(0,n.dims.n_radio),777 if admitted else 0)
    setval(n,"route_hop",(0,0,1),1)
    setval(n,"route_expiry",(0,0,1),t+1_000_000)
    setval(n,"state",(0,1),ST_TX if busy else ST_IDLE)
    setval(n,"deadline",(0,1),t+15 if busy else NEVER_US)
    return n,t

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("retries,admitted,busy",[
    (0,False,True),(0,False,False),(0,True,True),
    (1,True,True),(1,False,True),(2,False,True),(1,False,False)])
def test_cca_poll_delay_and_owner_preserve_slot_feed_and_rng(device,retries,admitted,busy):
    n,t=retry_network(device,retries,admitted,busy)
    before=n.data["rng"].numpy().copy()
    wp.launch(arm,1,[n.state,n.dims,t],device=device)
    due=int(n.data["source_listen_poll_due"].numpy()[0,n.dims.n_radio])
    if retries==0 and not admitted:assert due==t+10
    elif busy:assert due==t+n.dims.slot_us
    else:
        assert due==NEVER_US
        assert int(n.data["deadline"].numpy()[0,0])==t+n.dims.difs_us
    assert int(n.data["backoff_rem"].numpy()[0,n.dims.n_radio])==777
    np.testing.assert_array_equal(n.data["rng"].numpy(),before)
    assert int(n.data["overflow"].numpy()[0])==0
