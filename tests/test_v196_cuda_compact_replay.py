"""V196: FP16 stored obs with correct terminal and pending next observations."""
import math
import pytest
import torch
from types import SimpleNamespace
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay,compact_bytes


def make(capacity=12,envs=3,final_capacity=8,device='cpu'):
    return CudaCompactReplay(capacity,(6,553),3318,device=device,envs=envs,
                             final_capacity=final_capacity)


def insert(b,old,nxt,term=None):
    n=old.shape[0]
    if term is None:term=torch.zeros(n)
    a=SimpleNamespace(continuous=torch.ones(n,6,2)*0.23,
                      destination=torch.zeros(n,6,dtype=torch.int64))
    b.add_batch(old,old.reshape(n,-1),a,torch.arange(n).float(),
                nxt,nxt.reshape(n,-1),term)


def obs(values,envs=3):
    x=torch.zeros(envs,6,553)
    for i in range(envs):
        x[i].fill_(float(values[i]))
    return x


def decode(buffer,slots):
    idx=torch.tensor(slots,dtype=torch.long)
    kind=buffer._kind[idx]
    nxt=torch.empty_like(buffer.data['observation'][idx])
    for j,slot in enumerate(slots):
        if int(kind[j])==0:
            nxt[j]=buffer._pending_next[int(buffer._pending_ref[slot])]
        elif int(kind[j])==1:
            nxt[j]=buffer.data['observation'][int(buffer._next[slot])]
        elif int(kind[j])==2:
            nxt[j]=buffer._sparse[int(buffer._sparse_ref[slot])]
        else:raise AssertionError('invalid')
    return nxt.float()


def test_exact_terminal_before_autoreset_and_pending():
    b=make()
    t0=obs([.13,.27,.31]); next0=obs([.28,.42,.76])
    insert(b,t0,next0)
    torch.testing.assert_close(decode(b,[0,1,2]),next0.half().float(),rtol=0,atol=0)
    # Env0/2 continue normally, env1 was reset to a new initial observation.
    t1=obs([.28,.01,.76]); next1=obs([.35,.20,.82])
    insert(b,t1,next1,term=torch.tensor([0.,0.,1.]))
    assert [int(b._kind[i]) for i in range(3)]==[1,2,1]
    torch.testing.assert_close(decode(b,[0,1,2]),next0.half().float(),rtol=0,atol=0)
    torch.testing.assert_close(decode(b,[3,4,5]),next1.half().float(),rtol=0,atol=0)
    assert b.final_obs_peak==1


def test_wrap_around_never_gives_overwritten_successor_or_stale_final_obs():
    b=make(capacity=12,envs=3,final_capacity=10)
    expected={}
    for step in range(19):
        v=obs([step+.01,step+.02,step+.03])
        nex=obs([step+1+.01,step+1+.02,step+1+.03])
        if step%4==0:nex[1].fill_(step+1.71)
        for env in range(3):
            expected[(step*3+env)%12]=nex[env].half().float().clone()
        insert(b,v,nex)
        assert len(b)<=12 and b.index%3==0
        # Check *every* occupied ring slot's next_obs, including pre-reset
        # sparse finals and successors after multiple overwrites.
        for slot,ground_truth in expected.items():
            got=decode(b,[slot])[0]
            torch.testing.assert_close(got,ground_truth,rtol=0,atol=0)
    assert b.final_obs_peak>0
    assert b.final_obs_peak<=10


def test_sample_returns_fp32_flattened_states_actions():
    b=make(capacity=24,envs=3)
    for s in range(3):
        insert(b,obs([s+.1,s+.2,s+.3]),obs([s+1+.1,s+1+.2,s+1+.3]))
    v=b.sample(5,target_device='cpu')
    assert set(v)=={'observation','next_observation','state','next_state','continuous','destination','reward','terminated'}
    assert v['observation'].dtype==torch.float32
    assert v['next_observation'].dtype==torch.float32
    assert v['state'].shape==(5,3318)
    assert torch.equal(v['state'],v['observation'].reshape(5,-1))
    assert torch.equal(v['next_state'],v['next_observation'].reshape(5,-1))
    assert b.allocated_bytes==compact_bytes(24,3,final_capacity=8)


def test_invalid_n_or_bad_shapes_fail_closed():
    b=make()
    x=obs([1,2,3]);a=SimpleNamespace(continuous=torch.zeros(3,6,2),destination=torch.zeros(3,6,dtype=torch.long))
    with pytest.raises(ValueError,match='Fixed E'):
        b.add_batch(x[:2],x[:2].reshape(2,-1),a,torch.zeros(2),x[:2],x[:2].reshape(2,-1),torch.zeros(2))
    with pytest.raises(ValueError,match='do not flatten'):
        b.add_batch(x,x.reshape(3,-1)+1,a,torch.zeros(3),x,x.reshape(3,-1),torch.zeros(3))
    with pytest.raises(ValueError):make(capacity=10,envs=3)
    with pytest.raises(ValueError):make(capacity=3,envs=3)


def test_sparse_pool_overflow_is_error_not_silent_corruption():
    b=make(final_capacity=1)
    t0=obs([1,2,3]); next0=obs([11,12,13]);t1=obs([101,102,103])
    insert(b,t0,next0)
    with pytest.raises(MemoryError,match='exhausted'):
        insert(b,t1,next0)


def test_real_1024000_budget_and_refuse_nonmultiple_million():
    x=compact_bytes(1024000,1024,final_capacity=65536)
    assert 6.75 * 2**30 < x < 7.1 * 2**30
    with pytest.raises(ValueError):compact_bytes(1_000_000,1024)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Requires real T4x2')
def test_gpu1_replay_and_gpu0_env_two_cuda_devices():
    b=make(capacity=24,envs=3,device='cuda:1')
    old=obs([1,2,3]).to('cuda:0');nxt=obs([4,5,6]).to('cuda:0')
    insert(b,old,nxt)
    x=b.sample(3,target_device='cuda:1')
    assert x['state'].is_cuda and x['state'].device.index==1
    assert torch.equal(x['next_observation'].cpu(),nxt.half().float().cpu())
