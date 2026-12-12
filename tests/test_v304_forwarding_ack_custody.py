"""Red/green actual Warp CPU reception checks, UavNetSim-style admission ACK.

Upstream pinned Greedy/DSDV ACK only when destination receives or relay
accepts a packet; not a claim of IEEE802.11 PHY ACK meaning custody.
"""
import pytest
import warp as wp
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_SIFS,ST_TX,ST_WAIT_ACK


@wp.kernel
def _end_tx_v304(s:NetworkBuffersV67,d:SimDimsV67):
    _finish_tx_v67(s,d,0,0,1e-12,3.9810717)


def _set(s,key,where,value):
    wp.to_torch(s[key])[where]=value


def _frame(qcap=2):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=qcap,device='cpu')
    s=net.data
    for k,index,v in [
        ('now',(0,),1000),('state',(0,0),ST_TX),('state',(0,1),0),
        ('active_slot',(0,0),0),('next_hop',(0,0),1),
        ('tx_pkt_id',(0,0),17),('q_order',(0,0,0),0),
        ('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_pid',(0,0,0),17),('q_src',(0,0,0),0),
        ('q_dst',(0,0,0),2),('q_type',(0,0,0),0),
        ('q_seq',(0,0,0),123),('q_entries',(0,0,0),1),
        ('q_word0',(0,0,0,0),3<<12),('q_word1',(0,0,0,0),1),
        ('q_expiry',(0,0,0),10_000_000),('q_visited',(0,0,0),1),
        ('rx_lock',(0,1),0),('rx_sig',(0,1),10.0),
        ('rx_interf',(0,1),0.0),('gain',(0,0,1),1.0),
    ]:
        _set(s,k,index,v)
    return net


@pytest.mark.parametrize('reject,mod',[
 ('exceeded_hop', 'hops'),('visited_path','loop')
])
def test_rejected_relay_packet_is_not_hop_acked(reject,mod):
    net=_frame()
    s=net.data
    if mod=='hops':_set(s,'q_hops',(0,0,0),int(net.dims.max_hops))
    else:_set(s,'q_visited',(0,0,0),3) # receiver already visited
    wp.launch(_end_tx_v304,dim=1,inputs=[net.state,net.dims],device='cpu')
    assert int(s['q_count'].numpy()[0,1])==0, 'rejection has no custody'
    assert int(s['q_count'].numpy()[0,0])==1, 'source still owns frame until ACK'
    assert int(s['state'].numpy()[0,0])==ST_WAIT_ACK
    assert int(s['state'].numpy()[0,1])!=ST_SIFS, reject+' scheduled false ACK'


def test_newly_admitted_packet_ack_after_enqueue():
    net=_frame()
    s=net.data
    wp.launch(_end_tx_v304,dim=1,inputs=[net.state,net.dims],device='cpu')
    assert int(s['q_count'].numpy()[0,1])==1
    assert int(s['state'].numpy()[0,1])==ST_SIFS


def test_duplicate_already_admitted_can_ack_even_if_queue_becomes_full():
    net=_frame(qcap=1)
    s=net.data
    # The packet was previously accepted, recorded in receiver replay filter.
    _set(s,'received_pid',(0,1,0),17)
    _set(s,'q_order',(0,1,0),0)
    _set(s,'q_used',(0,1,0),1)
    _set(s,'q_count',(0,1),1)
    wp.launch(_end_tx_v304,dim=1,inputs=[net.state,net.dims],device='cpu')
    assert int(s['q_count'].numpy()[0,1])==1
    assert int(s['state'].numpy()[0,1])==ST_SIFS


def test_expired_application_packet_can_have_link_ack_without_new_custody():
    """Explicit separation of already-decoded PHY frame and application expiry."""
    net=_frame()
    s=net.data
    _set(s,'q_expiry',(0,0,0),500)
    wp.launch(_end_tx_v304,dim=1,inputs=[net.state,net.dims],device='cpu')
    assert int(s['q_count'].numpy()[0,1])==0
    assert int(s['stats_ttl'].numpy()[0])>=1
    assert int(s['state'].numpy()[0,1])==ST_SIFS
