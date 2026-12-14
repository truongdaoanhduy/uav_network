"""Source feed admission precedes DIFS/listening; it is not part of DIFS."""
import pytest
import warp as wp
from tests.test_v415_source_cca_poll import network,setval,arm,poll_and_arm
from zhang_xue.gpu.state_v67 import ST_IDLE,ST_TX,ST_DIFS

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('busy_before_feed',[False,True])
def test_initial_idle_channel_is_checked_again_only_after_feed_admission(device,busy_before_feed):
    n=network(device);t=1_000_000
    setval(n,'state',(0,1),ST_IDLE)
    wp.launch(arm,1,[n.state,n.dims,t],device=device)
    assert int(n.data['state'].numpy()[0,0])==ST_IDLE
    assert int(n.data['source_listen_poll_due'].numpy()[0,n.dims.n_radio])==t+10
    if busy_before_feed:setval(n,'state',(0,1),ST_TX)
    n.data['now'].fill_(t+10)
    wp.launch(poll_and_arm,1,[n.state,n.dims,t+10],device=device)
    if busy_before_feed:
        assert int(n.data['state'].numpy()[0,0])==ST_IDLE
        assert int(n.data['source_listen_poll_due'].numpy()[0,n.dims.n_radio])==t+30
    else:
        assert int(n.data['state'].numpy()[0,0])==ST_DIFS
        assert int(n.data['deadline'].numpy()[0,0])==t+10+n.dims.difs_us
