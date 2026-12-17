"""Every live terminal/truncated next state must survive even maximal boundary churn."""
import pytest
import torch
from baselines_clean.unified_e2e_agents_v414 import build_replay_buffer

def make(device='cpu',**extra):
    return build_replay_buffer(num_envs=16,steps_per_env=32,num_agents=1,
        obs_dim=1,cont_dim=1,disc_dim=0,device=torch.device(device),**extra)

def fill(r,all_boundary=False):
    expected={}
    for step in range(4*r.time_capacity+3):
        obs=(torch.arange(16,device=r.device)+step*16).float().view(16,1,1)
        term=(torch.arange(16,device=r.device)+step)%8==0
        trunc=(torch.arange(16,device=r.device)+step)%8==1
        if all_boundary:term[:]=True
        nxt=obs+16
        nxt[term|trunc]=-obs[term|trunc]-100
        r.add_step(obs=obs,act_cont=torch.zeros_like(obs),reward=torch.zeros(16,device=r.device),
                   next_obs=nxt,terminated=term,truncated=trunc)
        for a,b in zip(obs.flatten().cpu().tolist(),nxt.flatten().cpu().tolist()):expected[a]=b
    return expected

@pytest.mark.parametrize('all_boundary',[False,True])
def test_default_factory_keeps_exact_next_states_after_four_ring_wraps(all_boundary):
    r=make()
    assert r.boundary_capacity==r.capacity
    expected=fill(r,all_boundary)
    times=torch.arange(32).repeat_interleave(16)
    worlds=torch.arange(16).repeat(32)
    r._draw_indices=lambda batch:(times,worlds)
    batch=r.sample(512)
    assert batch['valid_mask'].all()
    want=torch.tensor([expected[x] for x in batch['obs'].flatten().tolist()])
    assert torch.equal(batch['next_obs'].flatten(),want)
    assert int(r._stat_pre_resample_overwritten)==0

def test_uniform_boundary_fraction_and_exact_resume():
    torch.manual_seed(44);r=make();fill(r)
    state=r.state_dict();restored=make();restored.load_state_dict(state)
    seed=torch.get_rng_state();a=r.sample(100000)
    torch.set_rng_state(seed);b=restored.sample(100000)
    for key in a:assert torch.equal(a[key],b[key]),key
    fraction=((a['terminated']>0)|(a['truncated']>0)).float().mean().item()
    assert abs(fraction-.25)<.006
    assert a['valid_mask'].all()

def test_explicit_legacy_storage_is_not_silently_upgraded():
    # Historical experiments retain exact layout; the active default is lossless.
    assert make(boundary_capacity=32).boundary_capacity==32

def test_primary_million_profile_uses_full_boundary_storage_without_allocating(monkeypatch):
    import baselines_clean.gpu_ring_replay_1m_fp32 as module
    monkeypatch.setattr(module,'GpuRingReplayFP32',lambda **kw:kw)
    result=build_replay_buffer(num_envs=1024,steps_per_env=977,num_agents=6,
        obs_dim=91,cont_dim=5,disc_dim=8,device=torch.device('cpu'))
    assert result['boundary_capacity']==1000448


def test_main_profile_carries_full_storage_and_owner_selected_contact():
    import json,subprocess,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,str(root/'scripts/v421_train_only_utd4.py'),
        '--outer-steps','8','--dry-run'],cwd=root,capture_output=True,text=True,check=True)
    data=json.loads(result.stdout)
    assert data['contact_rule']=='v421_closed'
    assert data['boundary_storage_capacity']==data['allocated_replay_capacity']==1000448
    cmd=data['command']
    assert cmd[cmd.index('--boundary-capacity')+1]=='0'
    from baselines_clean.unified_e2e_cli_v414 import build_parser
    assert build_parser().parse_args([]).boundary_capacity==0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')
@pytest.mark.parametrize('all_boundary',[False,True])
def test_cuda_keeps_live_boundary_bytes_and_exact_replay_resume(all_boundary):
    r=make('cuda:0');expected=fill(r,all_boundary)
    times=torch.arange(32,device=r.device).repeat_interleave(16)
    worlds=torch.arange(16,device=r.device).repeat(32)
    draw=r._draw_indices
    r._draw_indices=lambda size:(times,worlds)
    batch=r.sample(512)
    assert batch['valid_mask'].all()
    want=torch.tensor([expected[x] for x in batch['obs'].flatten().cpu().tolist()])
    assert torch.equal(batch['next_obs'].flatten().cpu(),want)
    assert int(r._stat_pre_resample_overwritten)==0
    r._draw_indices=draw
    restored=make('cuda:0');restored.load_state_dict(r.state_dict())
    seed=torch.cuda.get_rng_state(r.device)
    a=r.sample(4096);torch.cuda.set_rng_state(seed,r.device);b=restored.sample(4096)
    for key in a:assert torch.equal(a[key],b[key]),key
