"""Parity and sparse ownership tests for opt-in fixed-shape GPU replay."""
from types import SimpleNamespace
import pytest
import torch
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
from scripts.gpu.v197_cuda_zero_sync_replay import CudaZeroSyncCompactReplay,compact_bytes_zero_sync


def _push(obj,obs,nxt):
    n=obs.shape[0]
    action=SimpleNamespace(continuous=torch.ones(n,6,2,device=obs.device)*.1,
                           destination=torch.zeros(n,6,device=obs.device,dtype=torch.int64))
    reward=torch.arange(n,device=obs.device,dtype=torch.float32)
    obj.add_batch(obs,obs.reshape(n,-1),action,reward,nxt,nxt.reshape(n,-1),
                  torch.zeros(n,device=obs.device))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_replay_matches_original_across_wrap_terminal_and_pending(device):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.manual_seed(44)
    orig=CudaCompactReplay(60,(6,553),3318,device=device,envs=5,final_capacity=60,seed=51)
    new=CudaZeroSyncCompactReplay(60,(6,553),3318,device=device,envs=5,final_capacity=60,seed=51)
    prev=None
    for step in range(49):
        cur=torch.randn((5,6,553),device=device)*.1
        if prev is not None:
            cur=prev.clone()
            if step%3==0:cur[2].fill_(step/10)
            if step%7==0:cur[4].fill_(step/20)
        nex=cur+torch.rand_like(cur)*.01
        _push(orig,cur,nex)
        _push(new,cur,nex)
        prev=nex
        if step>0:
            a=orig.sample(min(13,len(orig)),target_device=device)
            b=new.sample(min(13,len(new)),target_device=device)
            for key in a:
                torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    assert new.allocated_bytes==compact_bytes_zero_sync(60,5,final_capacity=60)
    assert 0<new.final_obs_peak<=60
    if device.startswith('cuda'):torch.cuda.synchronize()


def test_full_sparse_pool_recycles_evicted_entries_in_same_step_without_false_overflow():
    # Two vector slots (6 transitions), final pool of just 3 entries.
    # At each step all 3 terminal observations need exact sparse storage.
    # The old V196 allocator may fail before releasing evictions.
    obj=CudaZeroSyncCompactReplay(6,(6,553),3318,device='cpu',envs=3,final_capacity=3)
    for t in range(40):
        cur=torch.full((3,6,553),100.+t)
        nex=torch.full((3,6,553),200.+t)
        _push(obj,cur,nex)
        x=obj.sample(3)
        assert x['next_observation'].shape==(3,6,553)
        assert 0<=int(obj._active_count)<=3
    assert obj.final_obs_peak==3


def test_sparse_overflow_and_invalid_kind_fail_closed_on_cpu():
    obj=CudaZeroSyncCompactReplay(9,(6,553),3318,device='cpu',envs=3,final_capacity=2)
    a=torch.zeros(3,6,553)
    _push(obj,a,a)
    with pytest.raises(MemoryError,match='exhausted'):
        _push(obj,a+1,a+2)
    other=CudaZeroSyncCompactReplay(9,(6,553),3318,device='cpu',envs=3,final_capacity=5)
    _push(other,a,a)
    other._kind[0]=255
    # Sample could miss idx0; all three must be invalid to test unconditionally.
    other._kind[:3]=255
    with pytest.raises(RuntimeError,match='missing_next_obs_reference'):
        other.sample(3)
