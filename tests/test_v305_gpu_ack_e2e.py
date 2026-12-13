"""Real-Warp CPU/CUDA packet admission and E2E DS watermark regression.

No oracle changes: source generates evidence, GCS receives a real packed
DATA, application ACK advances the SAME packet's pending snapshot.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67,_deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_SIFS,ST_TX,ST_WAIT_ACK

@wp.kernel
def _rx_frame(s:NetworkBuffersV67,d:SimDimsV67):
    _finish_tx_v67(s,d,0,0,1e-12,3.9810717)

@wp.kernel
def _deliver_gcs_e2e(s:NetworkBuffersV67,d:SimDimsV67,seq:int,slot:int):
    _deliver_data_v67(s,d,0,d.gcs_id,0,slot,0,seq)

@wp.kernel
def _deliver_ack_to_origin(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,0,d.gcs_id,seq)

def _set(s,k,index,value):
    wp.to_torch(s[k])[index]=value

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('rejection',['hop','loop','queue','admit','duplicate'])
def test_admission_and_ack_reject_on_actual_device(device,rejection):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=1 if rejection in ('queue','duplicate') else 2,device=device)
    s=net.data
    for key,index,val in [
        ('now',(0,),1000),('state',(0,0),ST_TX),('state',(0,1),0),
        ('active_slot',(0,0),0),('next_hop',(0,0),1),('tx_pkt_id',(0,0),17),
        ('q_order',(0,0,0),0),('q_used',(0,0,0),1),('q_count',(0,0),1),
        ('q_pid',(0,0,0),17),('q_src',(0,0,0),0),('q_dst',(0,0,0),2),
        ('q_type',(0,0,0),0),('q_seq',(0,0,0),123),('q_entries',(0,0,0),1),
        ('q_word0',(0,0,0,0),3<<12),('q_word1',(0,0,0,0),1),
        ('q_expiry',(0,0,0),10000000),('q_visited',(0,0,0),1),
        ('rx_lock',(0,1),0),('rx_sig',(0,1),10.),
        ('rx_interf',(0,1),0.),('gain',(0,0,1),1.),
    ]: _set(s,key,index,val)
    if rejection=='hop':_set(s,'q_hops',(0,0,0),int(net.dims.max_hops))
    if rejection=='loop':_set(s,'q_visited',(0,0,0),3)
    if rejection in ('queue','duplicate'):
        for key,index,val in [
            ('q_order',(0,1,0),0),('q_used',(0,1,0),1),('q_count',(0,1),1),
        ]:_set(s,key,index,val)
    if rejection=='duplicate':_set(s,'received_pid',(0,1,0),17)
    wp.launch(_rx_frame,dim=1,inputs=[net.state,net.dims],device=device)
    state=int(s['state'].numpy()[0,1])
    count=int(s['q_count'].numpy()[0,1])
    expected_ack=rejection in ('admit','duplicate')
    assert (state==ST_SIFS)==expected_ack,(device,rejection,state,count)
    assert count==(1 if rejection in ('admit','queue','duplicate') else 0)
    assert int(s['state'].numpy()[0,0])==ST_WAIT_ACK


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_real_packed_data_gcs_and_delayed_e2e_ack(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device)
    s=net.data
    gcs=2
    # Source own-origin evidence on grid cell 1 at generation 4.
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,1),4)
    _set(s,'ledger_pos',(0,0,0,1),256)
    _set(s,'ledger_neg',(0,0,0,1),0)
    dst=wp.array(np.array([[gcs,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    assert int(s['pending_valid'].numpy()[0,0,1])==1
    seq=int(s['pending_seq'].numpy()[0,0,1])
    assert int(s['q_count'].numpy()[0,0])==1
    wp.launch(_deliver_gcs_e2e,dim=1,inputs=[net.state,net.dims,seq,0],device=device)
    assert int(s['ledger_gen'].numpy()[0,gcs,0,1])==4
    assert int(s['stats_gcs'].numpy()[0])==1
    # GCS already possesses the evidence but source watermark has NOT
    # been advanced until it actually receives E2E ACK.
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])<4
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])==4
    assert int(s['pending_valid'].numpy()[0,0,1])==0
    # Duplicate ACK cannot move watermark backward or count twice.
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,gcs,1])==4
    assert int(s['stats_e2e'].numpy()[0])==1


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_gcs_duplicate_data_after_lost_e2e_ack_is_idempotent(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA driver unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,device=device)
    s=net.data
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,1),7)
    _set(s,'ledger_pos',(0,0,0,1),512)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    seq=int(s['pending_seq'].numpy()[0,0,1])
    for _ in range(2):
        wp.launch(_deliver_gcs_e2e,dim=1,inputs=[net.state,net.dims,seq,0],device=device)
    assert int(s['ledger_gen'].numpy()[0,2,0,1])==7
    assert int(s['ledger_pos'].numpy()[0,2,0,1])==512
    assert int(s['stats_gcs'].numpy()[0])==1
    assert int(s['q_count'].numpy()[0,2])==2 # retransmitted E2E ACKs
    wp.launch(_deliver_ack_to_origin,dim=1,inputs=[net.state,net.dims,seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,1])==7
