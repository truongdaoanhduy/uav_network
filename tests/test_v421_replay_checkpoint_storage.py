"""Checkpoint snapshots must not serialize unused allocator contents."""
import pytest
import torch

from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32


def replay():
    return GpuRingReplayFP32(num_envs=2,time_capacity=5,num_agents=2,obs_dim=12,
        cont_dim=2,disc_dim=0,boundary_capacity=4,device='cpu')


def populate(r):
    # A deterministic stand-in for unknown previous contents of torch.empty.
    r.obs.fill_(12345.);r.act_cont.fill_(12345.);r.reward.fill_(12345.)
    r.boundary_next_obs.fill_(12345.)
    for step in range(2):
        obs=torch.full((2,2,12),float(step));obs[...,9]=1
        nxt=obs+1;nxt[...,9]=1
        r.add_step(obs=obs,act_cont=torch.zeros(2,2,2),reward=torch.ones(2),
            next_obs=nxt,terminated=torch.tensor([step==0,False]),truncated=torch.zeros(2,dtype=torch.bool))


def test_unused_checkpoint_storage_is_zero_without_mutating_live_replay():
    r=replay();populate(r)
    state=r.state_dict();tensors=state['tensors']
    for name in ('obs','act_cont','reward','terminated','truncated'):
        assert not tensors[name][2:].any(),name
    used=int(tensors['_boundary_ptr'])
    assert not tensors['boundary_next_obs'][used:r.boundary_capacity].any()
    assert not tensors['boundary_next_obs'][r.boundary_capacity:].any()
    assert (r.obs[2:]==12345.).all()
    assert (r.boundary_next_obs[used:r.boundary_capacity]==12345.).all()


def test_sanitized_snapshot_retains_exact_logical_samples_after_resume():
    source=replay();populate(source)
    resumed=replay();resumed.load_state_dict(source.state_dict())
    for _ in range(4):
        state=torch.get_rng_state();a=source.sample(32)
        torch.set_rng_state(state);b=resumed.sample(32)
        for key,value in a.items():
            if isinstance(value,torch.Tensor):assert torch.equal(value,b[key]),key
