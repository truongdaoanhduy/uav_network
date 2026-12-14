"""Coalesced CCA polls must observe a new frozen-PHY block on the old slot grid."""
import pytest
import torch
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NEVER_US,ST_TX,ST_IDLE,ST_DIFS
from tests.test_v415_busy_cca_poll_coalescing import _put


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('carrier_clears',[False,True])
def test_coalesced_busy_poll_rechecks_carrier_after_phy_block_boundary(device,carrier_clears):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('requires Vast GPU')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device=device,
        q_cap=16,routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    # A real-size frame can straddle the 1.6s boundary (600ms warmup + 1s).
    start=1_599_983
    n.data['now'].fill_(start)
    n.data['hello_due'].fill_(NEVER_US)
    n.data['source_listen_poll_due'].fill_(NEVER_US)
    n.data['radio_in_blackout_v396'].zero_()
    for key,index,value in [
        ('hello_pending',(0,0),1),('backoff_rem',(0,n.dims.n_radio),-1),
        ('state',(0,1),ST_TX),('deadline',(0,1),1_600_200),
        ('gain',(0,1,0),1.e-3),
        ('source_listen_poll_due',(0,n.dims.n_radio),start)]:
        _put(n,key,index,value)
    n.step(duration_us=17,max_events=4096,check_host_guards=False)
    assert int(n.data['now'].numpy()[0])==1_600_000
    assert int(n.data['source_listen_poll_due'].numpy()[0,n.dims.n_radio])==1_600_203
    if carrier_clears:
        # New geometry/channel gain at the next tick; the frame still transmits.
        _put(n,'gain',(0,1,0),0.)
    n.step(duration_us=10,max_events=4096,check_host_guards=False)
    assert int(n.data['overflow'].numpy()[0])==0
    if carrier_clears:
        assert int(n.data['state'].numpy()[0,0])==ST_DIFS
        # Original polls are start + k*20us, so the first new poll is 1.600003s.
        assert int(n.data['deadline'].numpy()[0,0])==1_600_003+n.dims.difs_us
    else:
        assert int(n.data['state'].numpy()[0,0])==ST_IDLE
        assert int(n.data['source_listen_poll_due'].numpy()[0,n.dims.n_radio])==1_600_203
