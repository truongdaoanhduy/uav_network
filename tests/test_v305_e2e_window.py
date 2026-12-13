"""Independent E2E per-destination W1/2/4 snapshot integrity, CPU+CUDA."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_e2e_ack_v67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67


@wp.kernel
def _accept_e2e(s:NetworkBuffersV67,d:SimDimsV67,seq:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,d,0,0,d.gcs_id,seq)

def _set(s,k,where,v):
    wp.to_torch(s[k])[where]=v


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('w',[1,2,4])
def test_multiple_outstanding_distinct_snapshots_and_reverse_ack(device,w):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        enable_data_mule=False,window_per_destination=w,device=device)
    s=net.data
    assert int(net.dims.p_cap)==2*w
    # Four distinct evidence entries. Each pending may contain only K=1.
    _set(s,'now',(0,),1000000)
    for cid in range(4):
        _set(s,'ledger_gen',(0,0,0,cid),cid+1)
        _set(s,'ledger_pos',(0,0,0,cid),cid+20)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    for _ in range(w):
        wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    base=1*w  # 0->gcs(2) maps to destination_index=1
    valid=s['pending_valid'].numpy()[0,0,base:base+w]
    assert int(valid.sum())==w
    ids=s['pending_seq'].numpy()[0,0,base:base+w].astype(int).tolist()
    words=s['pending_word0'].numpy()[0,0,base:base+w,0].astype(int).tolist()
    cids=[(v>>3)&0x1ff for v in words]
    assert len(set(ids))==w
    assert len(set(cids))==w,('inflight duplicate',w,words)
    for seq in ids[::-1]:
        wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,int(seq)],device=device)
    assert int(s['pending_valid'].numpy()[0,0,base:base+w].sum())==0
    ack=s['ack_origin_gen'].numpy()[0,0,2,:4]
    for c in cids:
        assert int(ack[c])==c+1
    wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,int(ids[0])],device=device)
    assert int(s['pending_valid'].numpy()[0,0,base:base+w].sum())==0
    assert int(s['stats_e2e'].numpy()[0])==w


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_late_ack_for_reused_slot_must_not_ack_new_packet(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        enable_data_mule=False,window_per_destination=2,device=device)
    s=net.data
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,0),11)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    old_seq=int(s['pending_seq'].numpy()[0,0,2])
    # Set an expired slot; it may be reassigned to newer evidence.
    _set(s,'now',(0,),11000002)
    _set(s,'ledger_gen',(0,0,0,0),12)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    pending=s['pending_valid'].numpy()[0,0,2:4]
    assert int(pending.sum())>=1
    seqs=s['pending_seq'].numpy()[0,0,2:4]
    assert any(int(v)!=old_seq for v in seqs)
    wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,old_seq],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,0])<12
    wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,int(max(seqs))],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,0])==12


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_newer_generation_can_be_in_flight_then_older_ack_cannot_rollback(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        enable_data_mule=False,window_per_destination=2,device=device)
    s=net.data
    _set(s,'now',(0,),1000000)
    _set(s,'ledger_gen',(0,0,0,1),5)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    seq5=int(s['pending_seq'].numpy()[0,0,2])
    _set(s,'ledger_gen',(0,0,0,1),6)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    seq6=int(s['pending_seq'].numpy()[0,0,3])
    assert seq6!=seq5
    assert int(s['pending_valid'].numpy()[0,0,2:4].sum())==2
    wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,seq6],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,1])==6
    wp.launch(_accept_e2e,dim=1,inputs=[net.state,net.dims,seq5],device=device)
    assert int(s['ack_origin_gen'].numpy()[0,0,2,1])==6
    assert not s['pending_valid'].numpy()[0,0,2:4].any()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_same_inflight_evidence_is_not_resent_when_w_has_room(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        enable_data_mule=False,window_per_destination=4,device=device)
    s=net.data
    _set(s,'ledger_gen',(0,0,0,0),9)
    dst=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device=device)
    for i in range(4):
        wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dst],device=device)
    assert int(s['q_count'].numpy()[0,0])==1
    assert int(s['pending_valid'].numpy()[0,0,4:8].sum())==1


@pytest.mark.parametrize('bad',[-1,0,3,5,True,1.5,'4'])
def test_invalid_window_fails_closed_before_allocation(bad):
    with pytest.raises(ValueError,match='window_per_destination'):
        WarpCompressedRadioNetworkV67(1,device='cpu',window_per_destination=bad)


def test_pending_window_memory_estimation_matches_runtime_allocation():
    from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67
    size={}
    for w in (1,2,4):
        estimated=backing_bytes_per_environment_v67(2,2,q_cap=8,k_entries=4,pending_window=w)
        via_runtime=WarpCompressedRadioNetworkV67.active_soa_bytes_per_environment(
            2,2,8,k_entries=4,pending_window=w)
        assert estimated==via_runtime
        net=WarpCompressedRadioNetworkV67(
            1,num_uavs=2,grid_w=2,q_cap=8,k_entries=4,window_per_destination=w)
        assert net.data['pending_valid'].shape==(1,2,2*w)
        assert net.data['pending_word0'].shape==(1,2,2*w,4)
        size[w]=estimated
    assert size[1]<size[2]<size[4]
