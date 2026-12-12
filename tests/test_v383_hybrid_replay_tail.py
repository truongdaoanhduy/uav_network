from types import SimpleNamespace
import torch
from uav_network.algorithms.core.hybrid_replay import HybridMeasuredReplay

def insert(r,n):
    o=torch.zeros(n,2,13);s=torch.zeros(n,26)
    a=SimpleNamespace(continuous=torch.zeros(n,2,3),destination=torch.zeros(n,2,dtype=torch.long))
    r.add_batch(o,s,a,torch.zeros(n),o,s,torch.zeros(n))

def test_loading_smaller_snapshot_clears_previous_measurement_tail():
    r=HybridMeasuredReplay(8,(2,13),26,hot_device='cpu')
    insert(r,8);r.sample(8)
    small=HybridMeasuredReplay(8,(2,13),26,hot_device='cpu');insert(small,1)
    r.load_state_dict(small.state_dict(copy=True))
    assert bool((r.born[1:]==-1).all())
    assert not bool(r.seen[1:].any())
    insert(r,1)
    assert r.known_rows==r.size==2
