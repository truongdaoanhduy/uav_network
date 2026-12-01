"""Checkpoint roundtrip for exact pending/sparse ring state incl. CUDA sample RNG."""
from __future__ import annotations
import pytest
import torch
from uav_network.algorithms.core.action_types import Action
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
from scripts.gpu.v201_compact_replay_state import capture_compact_ring,restore_compact_ring


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_compact_ring_resume_exact_successor_pending_sparse_and_sampling(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    E=4;R=16
    def make():return CudaCompactReplay(R,(6,553),3318,envs=E,
                                       final_capacity=32,device=device,seed=91)
    replay=make()
    def insert(bank,step,*,break_next=False):
        obs=torch.full((E,6,553),float(step)/10,device=device)
        obs[:,:,9]=1
        # If broken, pre-reset next observation differs from current obs on next step.
        nobs=obs.clone()
        if break_next:nobs[0,:,:]=-float(step)/10
        state=obs.reshape(E,-1)
        action=Action(torch.zeros(E,6,2,device=device),torch.zeros(E,6,device=device,dtype=torch.int64))
        rw=torch.arange(E,device=device,dtype=torch.float32)
        bank.add_batch(obs,state,action,rw,nobs,nobs.reshape(E,-1),torch.zeros(E,device=device))
    insert(replay,1,break_next=True)
    insert(replay,2)
    insert(replay,3)
    record=capture_compact_ring(replay)
    other=make()
    restore_compact_ring(other,record)
    def check_snapshot(x,y):
        assert x.capacity==y.capacity and x.size==y.size and x.index==y.index
        assert x._sparse_next==y._sparse_next
        assert x._free==y._free
        assert torch.equal(x._pending_next,y._pending_next)
        for k in x.data:assert torch.equal(x.data[k][:x.size],y.data[k][:y.size])
        for k in ('_kind','_next','_pending_ref','_sparse_ref'):
            assert torch.equal(getattr(x,k)[:x.size],getattr(y,k)[:y.size])
        assert torch.equal(x._sparse[:x._sparse_next],y._sparse[:y._sparse_next])
    check_snapshot(replay,other)
    for i in range(3):
        a=replay.sample(8);b=other.sample(8)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for step in (4,5,6):
        insert(replay,step,break_next=(step==4))
        insert(other,step,break_next=(step==4))
        check_snapshot(replay,other)
        a=replay.sample(8);b=other.sample(8)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_compact_ring_resume_rejects_incompatible_schema_and_missing_metadata():
    b=CudaCompactReplay(16,(6,553),3318,envs=4,final_capacity=32,device='cpu')
    record=capture_compact_ring(b)
    import copy
    bad=copy.deepcopy(record);bad.pop('pending_next')
    with pytest.raises(ValueError,match='Incomplete'):
        restore_compact_ring(b,bad)
    bad=copy.deepcopy(record);bad['envs']=8
    with pytest.raises(ValueError,match='count mismatch'):
        restore_compact_ring(b,bad)
    bad=copy.deepcopy(record);bad['pending_next']=torch.zeros(4,6,552,dtype=torch.float16)
    with pytest.raises(ValueError,match='Pending next'):
        restore_compact_ring(b,bad)


def test_p02_full_state_save_engine_dispatches_compact_ring_correctly(tmp_path):
    from scripts.gpu.p02_run_state import capture_replay,restore_replay
    b=CudaCompactReplay(16,(6,553),3318,envs=4,final_capacity=32,device='cpu')
    s=capture_replay(b)
    assert s['format']=='V201_CUDA_COMPACT_RING_V1'
    path=tmp_path/'exact_compact_snapshot.pt'
    torch.save(s,path)
    loaded=torch.load(path,weights_only=True)
    other=CudaCompactReplay(16,(6,553),3318,envs=4,final_capacity=32,device='cpu')
    restore_replay(other,loaded)
    assert other.size==b.size and other._sparse_next==b._sparse_next
    # Refuse plugging a compact snapshot into the older CPU FP32 backend.
    class FakeReplay:
        capacity=16
    with pytest.raises(ValueError,match='requires compact'):
        restore_replay(FakeReplay(),loaded)
