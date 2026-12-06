"""V302 runtime K/Q experiments; immutable defaults K=62 and Q=32 runtime.

K is DS app frame-size, not the 1024-byte payload used by UavNetSim.
"""
import pytest
from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params


def test_parameterized_runtime_uses_independent_k_and_q_memory():
    values={}
    for k in (16,32,62):
        for q in (32,64,127):
            net=WarpCompressedRadioNetworkV67(
                1,device='cpu',num_uavs=2,grid_w=2,
                q_cap=q,k_entries=k,
            )
            assert int(net.dims.k_entries)==k
            assert int(net.dims.q_cap)==q
            assert net.data['q_word0'].shape == (1,3,q,k)
            values[(k,q)]=backing_bytes_per_environment_v67(2,2,q_cap=q,k_entries=k)
    assert values[(16,32)]<values[(32,32)]<values[(62,32)]
    assert values[(16,32)]<values[(16,64)]<values[(16,127)]


@pytest.mark.parametrize('bad',[0,63,-1,True,1.5,'62'])
def test_invalid_k_rejected_before_allocate(bad):
    with pytest.raises(ValueError, match='k_entries'):
        WarpCompressedRadioNetworkV67(1,device='cpu',k_entries=bad)


def test_mission_frozen_defaults_and_v302_override():
    p=GPUWorldV79Params()
    assert p.packet_entries_per_frame==62
    assert p.queue_capacity==64
    assert p.data_frame_profile=='v300_legacy'
    with pytest.raises(ValueError,match='packet_entries_per_frame'):
        GPUWorldV79Params(packet_entries_per_frame=128).validate()


@pytest.mark.parametrize('k',[16,32,62])
def test_actual_warp_cpu_packet_contains_at_most_k_latest_dirty_records(k):
    import numpy as np
    import warp as wp
    import torch
    from zhang_xue.gpu.kernels.inject_v67 import inject_v67
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=20,q_cap=2,k_entries=k,device='cpu',enable_data_mule=False
    )
    s=net.data
    # 400 fresh local versions; GCS is app destination node 2.
    wp.to_torch(s['ledger_gen'])[0,0,0,:]=torch.arange(400,dtype=torch.int16)
    dest=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dest],device='cpu')
    assert int(s['q_count'].numpy()[0,0]) == 1
    assert int(s['q_entries'].numpy()[0,0,0]) == k
    w0=s['q_word0'].numpy()[0,0,0,:k]
    generations={(int(w)>>12)&0xFFFFF for w in w0}
    assert generations == set(range(400-k,400))


def test_w1_gate_keeps_pending_ack_record_while_new_evidence_arrives():
    import numpy as np
    import warp as wp
    from zhang_xue.gpu.kernels.inject_v67 import inject_v67
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,k_entries=1,device='cpu')
    s=net.data
    wp.to_torch(s['ledger_gen'])[0,0,0,0]=1
    dest=wp.array(np.array([[2,-1]],dtype=np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dest],device='cpu')
    assert int(s['q_count'].numpy()[0,0])==1
    old_seq=int(s['pending_seq'].numpy()[0,0,1])
    old_word=int(s['pending_word0'].numpy()[0,0,1,0])
    # Newer record is dirty, but app pending occupies that destination slot.
    wp.to_torch(s['ledger_gen'])[0,0,0,0]=2
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dest],device='cpu')
    assert int(s['q_count'].numpy()[0,0])==1
    assert int(s['pending_seq'].numpy()[0,0,1])==old_seq
    assert int(s['pending_word0'].numpy()[0,0,1,0])==old_word


def test_mule_on_existing_order_is_not_topk_freshness():
    """Current own-origin-first semantics: mule ON selects in cell-id order."""
    import numpy as np
    import warp as wp
    import torch
    from zhang_xue.gpu.kernels.inject_v67 import inject_v67
    n=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=20,q_cap=2,k_entries=16,
        enable_data_mule=True,device='cpu')
    s=n.data
    wp.to_torch(s['ledger_gen'])[0,0,0,:]=torch.arange(400,dtype=torch.int16)
    dest=wp.array(np.array([[2,-1]],np.int32),dtype=wp.int32,device='cpu')
    wp.launch(inject_v67,dim=(1,2),inputs=[n.state,n.dims,dest],device='cpu')
    gens=[(int(w)>>12)&0xFFFFF for w in s['q_word0'].numpy()[0,0,0,:16]]
    assert gens==list(range(16)) # current mechanism; AoI optimality NOT established
