import pytest
import torch
from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365

def same(a,b):
    if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:assert a==b

def test_cpu_world_replay_adam_and_rng_resume_matches_uninterrupted_training(tmp_path):
    torch.set_num_threads(1)
    kw=dict(envs=1,steps=8,seed=44,batch_size=2,learning_starts=1,
        replay_capacity=32,hello_frame_bytes=82,neighbor82_v377=True)
    continuous=tmp_path/'continuous.pt';split=tmp_path/'split.pt'
    a=run_one_hop_cpu_v365(**kw,checkpoint_path=continuous)
    first=run_one_hop_cpu_v365(**kw,checkpoint_path=split,stop_after_steps=4)
    assert first['steps']==4
    b=run_one_hop_cpu_v365(**kw,resume_path=split,checkpoint_path=split)
    assert a['training_updates']==b['training_updates']==7
    for key in ('reward_total','energy_total_battery_drain_j','gcs_packets','peer_packets','replay_size'):
        assert a[key]==b[key],key
    ac=torch.load(continuous,weights_only=True);bc=torch.load(split,weights_only=True)
    for key in ('world','model','replay','progress','torch_rng','numpy_rng','python_rng'):
        same(ac[key],bc[key])

def test_resume_rejects_changed_physical_and_policy_contract(tmp_path):
    path=tmp_path/'resume.pt'
    kw=dict(envs=1,steps=4,batch_size=2,learning_starts=1,replay_capacity=16,
        hello_frame_bytes=82,neighbor82_v377=True)
    run_one_hop_cpu_v365(**kw,checkpoint_path=path,stop_after_steps=2)
    with pytest.raises(ValueError,match='contract|configuration'):
        run_one_hop_cpu_v365(**kw,resume_path=path,ack_power_w=.5)
