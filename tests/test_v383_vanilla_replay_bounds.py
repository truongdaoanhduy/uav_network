import pytest
import torch
from uav_network.algorithms.baselines.vanilla import GPUHybridReplayBuffer

def replay():return GPUHybridReplayBuffer(3,2,12,24,2,3,torch.device('cpu'))
def add(r,n,bad=False):
    obs=torch.arange(n,dtype=torch.float32)[:,None,None].expand(n,2,12).clone()
    if bad:obs[0,0,0]=70000
    r.add_batch(obs,obs.flatten(1),torch.zeros(n,2,2),torch.ones(n,2,3)/3,
        torch.arange(n,dtype=torch.float32),obs.clone(),obs.flatten(1).clone(),torch.zeros(n),
        torch.ones(n,2,3,dtype=torch.bool),torch.ones(n,2,3,dtype=torch.bool))

def test_oversized_batch_retains_newest_rows_and_correct_cursor():
    r=replay();add(r,2);add(r,8)
    assert r.ptr==1 and r.size==3
    assert sorted(r.obs[:,0,0].tolist())==[5.,6.,7.]

def test_empty_sample_has_explicit_error():
    with pytest.raises(ValueError,match='empty'):replay().sample(2)

def test_fp16_replay_rejects_overflow_before_committing_any_transition():
    r=replay()
    with pytest.raises(ValueError,match='float16|FP16'):add(r,2,bad=True)
    assert r.ptr==0 and r.size==0
