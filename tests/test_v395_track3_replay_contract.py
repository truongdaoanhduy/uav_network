"""Track3 red->green: 1M SAMPLEABLE transitions, lossless FP32, truthful memory."""
import pytest
import torch
from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32, estimate_vram_bytes


def new_replay(T=4,E=3,F=16,D=12):
    return GpuRingReplayFP32(num_envs=E,time_capacity=T,num_agents=6,obs_dim=D,
                            cont_dim=4,disc_dim=8,boundary_capacity=F,device='cpu')


def push(buf,t,done=None):
    E,N,D=buf.num_envs,buf.num_agents,buf.obs_dim
    obs=torch.full((E,N,D),float(t),dtype=torch.float32)
    obs[...,1]=torch.arange(E).view(E,1)
    nxt=obs.clone().add_(1.)
    nxt[...,1]=obs[...,1] # environment ID persists across transition
    term=torch.zeros(E,dtype=torch.uint8)
    trunc=torch.zeros(E,dtype=torch.uint8)
    if done:
        for e,kind in done.items():
            (term if kind=='terminated' else trunc)[e]=1
            nxt[e].add_(.25)   # pre-reset final, NEVER post-reset obs
    buf.add_step(obs=obs,act_cont=torch.full((E,N,4),t/16.,dtype=torch.float32),
                 reward=torch.arange(E,dtype=torch.float32)+t, next_obs=nxt,
                 terminated=term,truncated=trunc,act_disc=torch.zeros(E,N,dtype=torch.uint8))
    return obs,nxt


def test_t3_01_full_t_times_e_sampleable_including_pending_frontier():
    r=new_replay(T=4,E=3)
    results=[push(r,t) for t in range(4)]
    assert len(r)==12, 'Time slot T-1 must be sampleable using pending_next before next add'
    assert r.valid_time_steps==4
    torch.manual_seed(42)
    batch=r.sample(1500)
    observed=batch['obs'][:,0,0].int()
    assert set(observed.tolist())=={0,1,2,3}
    for t in range(4):
        mask=observed==t
        assert torch.equal(batch['next_obs'][mask], results[t][1][batch['obs'][mask,0,1].long()])


def test_t3_02_refuse_implicit_fp16_to_fp32_cast():
    r=new_replay(T=3,E=2)
    obs=torch.zeros((2,6,12),dtype=torch.float16)
    with pytest.raises((TypeError,ValueError),match='float32|FP32'):
        r.add_step(obs=obs,act_cont=torch.zeros(2,6,4),reward=torch.zeros(2),
                   next_obs=obs.float(),terminated=torch.zeros(2),truncated=torch.zeros(2),
                   act_disc=torch.zeros(2,6,dtype=torch.uint8))


def test_t3_03_budget_reports_every_replay_allocation():
    r=new_replay(T=3,E=2)
    calc=r.estimate_vram_bytes()['total_bytes']
    actual=sum(v.element_size()*v.numel() for v in vars(r).values() if isinstance(v,torch.Tensor))
    assert calc==actual, (calc,actual)
    large=estimate_vram_bytes(num_envs=1024,time_capacity=977,num_agents=6,obs_dim=90,
                              cont_dim=4,disc_dim=8,boundary_capacity=32768)
    assert 2*1024**3 <large['total_bytes']<3*1024**3


def test_t3_04_terminal_truncated_true_final_and_wrap_bit_exact():
    r=new_replay(T=4,E=3,F=16)
    for t in range(13):
        push(r,t,{0:'terminated',1:'truncated'} if t%3==0 else None)
    assert len(r)==12
    for t in (9,10,11,12):
        for e in range(3):
            # deterministic gather oracle, not random sample
            phys=t%4
            assert r.obs[phys,e,0,0].item()==float(t)
    batch=r.sample(2500)
    assert batch['valid_mask'].all()
    for index in range(batch['obs'].shape[0]):
        t=int(batch['obs'][index,0,0]);e=int(batch['obs'][index,0,1]);
        expected=float(t)+1.+(.25 if t%3==0 and e in (0,1) else 0.)
        assert batch['next_obs'][index,0,0].item()==expected
        assert bool(batch['terminated'][index])==(t%3==0 and e==0)
        assert bool(batch['truncated'][index])==(t%3==0 and e==1)


def test_t3_05_checkpoint_roundtrip_preserves_pending_and_rng():
    r=new_replay(T=5,E=2)
    for t in range(3):push(r,t)
    # Unwritten live capacity may contain NaN; V421 sanitizes snapshot copies only.
    r.obs[-1].fill_(float('nan'))
    state=r.state_dict()
    other=new_replay(T=5,E=2)
    other.load_state_dict(state)
    assert len(other)==len(r)
    for name in ('obs','pending_next','boundary_id','act_cont'):
        left,right=getattr(other,name),state['tensors'][name]
        assert torch.equal(left.view(torch.uint8),right.view(torch.uint8))
    assert torch.isnan(r.obs[-1]).all()
    assert not other.obs[3:].any()
    torch.manual_seed(44);a=r.sample(64)
    torch.manual_seed(44);b=other.sample(64)
    for key in ('obs','next_obs','terminated','truncated'):
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
