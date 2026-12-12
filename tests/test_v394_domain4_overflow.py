"""D4-01/D4-19: fail closed without progressing after MAC event failure."""
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,ST_DIFS,PKT_DATA
from zhang_xue.gpu.kernels.events_v67 import step_v67
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67

@wp.kernel
def _setup_active_tx(s:NetworkBuffersV67):
    s.now[0]=0
    s.state[0,0]=wp.int8(ST_TX)
    s.deadline[0,0]=1000
    s.next_hop[0,0]=wp.int8(-1)


def test_d4_19_event_budget_overflow_does_not_bill_carry_airtime():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    wp.launch(_setup_active_tx,1,inputs=[n.state],device='cpu')
    wp.launch(step_v67,1,[n.state,n.dims,5000,0,.1,1.e-9,1.e-12,4.],device='cpu')
    assert int(n.data['overflow'].numpy()[0])==1
    assert int(n.data['event_count'].numpy()[0])==0
    assert int(n.data['tx_airtime'].numpy()[0,0])==0

@wp.kernel
def _setup_full_attempt_step(s:NetworkBuffersV67,d:SimDimsV67):
    s.now[0]=0
    slot=_qpush_v67(s,d,0,0,PKT_DATA,9999,0,1,9999,10000000,wp.uint32(1),0,1)
    s.route_hop[0,0,1]=wp.int8(1)
    s.route_expiry[0,0,1]=10000000
    s.state[0,0]=wp.int8(ST_DIFS)
    s.deadline[0,0]=0


def test_d4_01_full_attempt_registry_stops_step_without_fictitious_tx():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    import torch
    torch_view=wp.to_torch(n.data['source_attempt_key'])
    torch_view[0,0,0,:]=torch.arange(1,513,dtype=torch.int32)
    wp.to_torch(n.data['source_attempt_expiry'])[0,0,0,:]=10000000
    wp.launch(_setup_full_attempt_step,1,[n.state,n.dims],device='cpu')
    wp.launch(step_v67,1,[n.state,n.dims,10000,5000,.1,1.e-9,1.e-12,4.],device='cpu')
    assert int(n.data['overflow'].numpy()[0])==1
    assert int(n.data['event_count'].numpy()[0])<10
    assert int(n.data['stats_retransmit_started_v393'].numpy()[0])==0
    assert int(n.data['q_upstream_ttl'].numpy()[0,0,:].sum())==0
