import numpy as np
import pytest
import torch
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

def test_active_trainer_rejects_requested_updates_with_unreachable_batch():
    with pytest.raises(ValueError,match='batch|transitions'):
        run_one_hop_cpu_v365(envs=1,steps=3,batch_size=5000,learning_starts=0,
            updates_per_step=1,hello_frame_bytes=82,neighbor82_v377=True)

def test_tensor_ring_retains_newest_rows_beyond_old_4096_limit_and_resumes_rng():
    from uav_network.algorithms.core.one_hop_replay_v383 import JointTensorReplayV383
    r=JointTensorReplayV383(4100,90)
    def batch(ids):
        n=len(ids);v=torch.as_tensor(ids,dtype=torch.float32)
        return {'observation':v[:,None,None].expand(n,6,90),
          'next_observation':(v+1)[:,None,None].expand(n,6,90),
          'continuous':torch.zeros(n,6,4),'one_hot':torch.nn.functional.one_hot(torch.zeros(n,6,dtype=torch.long),8).float(),
          'reward':v,'terminated':torch.zeros(n)}
    r.add_batch(batch(range(4090)));r.add_batch(batch(range(4090,4110)))
    assert len(r)==4100
    sampled=r.sample(4100,np.random.default_rng(44))
    assert set(sampled['reward'].tolist())==set(range(10,4110))
    assert torch.equal(sampled['next_observation'][:,0,0],sampled['reward']+1)
    restored=JointTensorReplayV383(4100,90);restored.load_state_dict(r.state_dict())
    a=r.sample(32,np.random.default_rng(55));b=restored.sample(32,np.random.default_rng(55))
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

def test_active_trainer_uses_requested_tensor_capacity_and_real_updates():
    r=run_one_hop_cpu_v365(envs=2,steps=8,batch_size=4,learning_starts=1,
        replay_capacity=5000,hello_frame_bytes=82,neighbor82_v377=True)
    assert r['training_updates']==7
    assert r['current_replay_capacity']==5000
    assert r['replay_size']==16
    assert r['replay_storage']=='cpu_fp32_tensor_ring'
