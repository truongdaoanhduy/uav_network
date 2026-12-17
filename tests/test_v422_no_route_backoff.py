"""V422 must distinguish an absent route from a busy channel without changing other DES paths."""
import numpy as np
import pytest
import warp as wp
from tests.test_v415_source_cca_poll import network,setval
from zhang_xue.gpu.state_v67 import ST_IDLE,ST_BACKOFF,NEVER_US,PKT_DATA


def case(*,busy=False,routable=False,device="cpu"):
    n=network(device);t=1_000_000
    setval(n,'state',(0,1),ST_IDLE)
    if busy:
        from zhang_xue.gpu.state_v67 import ST_TX
        setval(n,'state',(0,1),ST_TX)
        setval(n,'deadline',(0,1),t+1000)
    setval(n,'hello_pending',(0,0),0)
    setval(n,'state',(0,0),ST_BACKOFF)
    setval(n,'deadline',(0,0),t)
    setval(n,'backoff_rem',(0,n.dims.n_radio),42)
    for key,val in [('q_count',1)]:
        setval(n,key,(0,0),val)
    for key,val in [('q_order',0),('q_used',1),('q_dst',1),('q_pid',42),
                    ('q_expiry',t+100000),('q_type',PKT_DATA)]:
        setval(n,key,(0,0,0),val)
    setval(n,'route_expiry',(0,0,1),t+10000 if routable else t-1)
    setval(n,'route_hop',(0,0,1),1 if routable else -1)
    return n


def test_no_route_does_not_schedule_a_busy_channel_poll():
    from baselines_clean.no_route_network_v422 import attach_network_v422
    a=case();b=case()
    h=attach_network_v422(b)
    a.step(duration_us=1);b.step(duration_us=1)
    assert int(a.data['source_listen_poll_due'].numpy()[0,a.dims.n_radio])==1_000_020
    assert int(b.data['source_listen_poll_due'].numpy()[0,b.dims.n_radio])==NEVER_US
    assert int(b.data['q_count'].numpy()[0,0])==1
    assert int(b.data['overflow'].numpy()[0])==0
    h.close()
    assert not hasattr(b,'_no_route_rule_v422')


@pytest.mark.parametrize('busy,routable',[(True,False),(True,True),(False,True)])
def test_other_paths_keep_every_network_array_identical(busy,routable):
    from baselines_clean.no_route_network_v422 import attach_network_v422
    a=case(busy=busy,routable=routable);b=case(busy=busy,routable=routable)
    h=attach_network_v422(b)
    a.step(duration_us=1);b.step(duration_us=1)
    assert a.data.keys()==b.data.keys()
    for key in a.data:np.testing.assert_array_equal(a.data[key].numpy(),b.data[key].numpy(),err_msg=key)
    h.close()


def test_double_attachment_is_rejected_and_close_is_idempotent():
    from baselines_clean.no_route_network_v422 import attach_network_v422
    n=case();original=n.step
    h=attach_network_v422(n)
    with pytest.raises(ValueError,match='already'):attach_network_v422(n)
    h.close();h.close()
    assert n.step==original
