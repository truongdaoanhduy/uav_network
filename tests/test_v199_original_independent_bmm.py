"""Reference-vs-BMM paired two-step update tests for the ORIGINAL 6 actor baselines."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import math
import pytest
import torch
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3,CanonicalContinuousMASAC
from scripts.gpu.v199_independent_bmm import IndependentBMMMATD3,IndependentBMMMASAC,_counterfactuals


def config():
    cfg=load_learner_config(Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    cfg.matd3.hidden_sizes=[16,16]
    cfg.masac.hidden_sizes=[16,16]
    return cfg


def transitions(batch=7):
    torch.manual_seed(498)
    a=torch.randn(batch,6,21)*.2
    b=torch.randn(batch,6,21)*.1
    a[:,:,9]=1.
    b[:,:,9]=1.
    b[0,:,9]=0.  # original target action mask, do not change agent loss
    return dict(observation=a,next_observation=b,state=a.reshape(batch,-1),
                next_state=b.reshape(batch,-1),continuous=torch.tanh(torch.randn(batch,6,2)*.3),
                reward=torch.randn(batch),terminated=torch.tensor([0.,0.,0.,1.,0.,0.,1.][:batch]))


@pytest.mark.parametrize('original,fast',[(CanonicalContinuousMATD3,IndependentBMMMATD3),
                                           (CanonicalContinuousMASAC,IndependentBMMMASAC)])
def test_two_updates_with_independent_actors_match_original(original,fast):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(47)
    a=original(config(),21,126,'cpu')
    b=fast(config(),21,126,'cpu')
    b.actors.load_state_dict(a.actors.state_dict())
    for name in ('critics_q1','critics_q2','target_q1','target_q2'):
        getattr(b,name).load_state_dict(getattr(a,name).state_dict())
    if original is CanonicalContinuousMATD3:
        b.target_actors.load_state_dict(a.target_actors.state_dict())
    else:
        with torch.no_grad(): b.log_alpha.copy_(a.log_alpha)
    assert len({id(v) for v in b.actors})==6
    assert len({id(v) for v in b.critics_q1})==6
    assert len(b.actor_opts)==6 and len(b.critic_opts)==6
    batch=transitions()
    for step in range(2):
        torch.manual_seed(80+step)
        r1=a.update(batch)
        torch.manual_seed(80+step)
        r2=b.update(batch)
        assert set(r1)==set(r2)
        for k in r1:
            assert math.isclose(r1[k],r2[k],rel_tol=0.0001,abs_tol=0.000005),(k,r1[k],r2[k])
        for names in ('actors','critics_q1','critics_q2','target_q1','target_q2'):
            for p,q in zip(getattr(a,names).parameters(),getattr(b,names).parameters()):
                torch.testing.assert_close(p,q,rtol=0.0002,atol=0.00002)
        if hasattr(a,'log_alpha'):
            torch.testing.assert_close(a.log_alpha,b.log_alpha,rtol=0.0001,atol=0.00001)


def test_counterfactuals_changes_exactly_one_action_of_each_agent():
    b,n=7,6
    s=torch.randn(b,41)
    act=torch.randn(b,n,2)
    predicted=torch.randn(n,b,2)
    out=_counterfactuals(s,act,predicted)
    assert tuple(out.shape)==(n,b,41+n*2)
    for i in range(n):
        x=out[i,:,41:].reshape(b,n,2)
        torch.testing.assert_close(x[:,i],predicted[i])
        for j in range(n):
            if j!=i:torch.testing.assert_close(x[:,j],act[:,j])


def test_bf16_rejected_without_cuda():
    m=IndependentBMMMATD3(config(),21,126,'cpu')
    with pytest.raises(RuntimeError,match='Ampere'):
        m.enable_amp_bf16()


@pytest.mark.parametrize('cls', [IndependentBMMMATD3, IndependentBMMMASAC])
def test_canonical_checkpoint_roundtrip_is_original_compatible(cls,tmp_path):
    torch.manual_seed(221)
    original=cls(config(),21,126,'cpu')
    original.update(transitions())
    saved=tmp_path/'canonical.pt'
    original.save(saved)
    loaded=cls.load(saved,'cpu')
    assert loaded.updates==original.updates
    assert len({id(a) for a in loaded.actors})==6
    for p,q in zip(loaded.parameters(),original.parameters()):
        torch.testing.assert_close(p,q,rtol=0,atol=0)


def test_topology_resolution_for_one_or_two_gpus():
    from scripts.gpu.v197_device_topology import resolve_gpu_topology
    s=resolve_gpu_topology('single',gpu_count=1)
    assert s['world_device']==s['learner_device']==s['replay_device']=='cuda:0'
    d=resolve_gpu_topology('dual',gpu_count=2)
    assert d['world_device']=='cuda:0'
    assert d['learner_device']==d['replay_device']=='cuda:1'
    assert resolve_gpu_topology('auto',gpu_count=1)==s
    assert resolve_gpu_topology('auto',gpu_count=2)==d
    with pytest.raises(RuntimeError,match='only one device'):
        resolve_gpu_topology('dual',gpu_count=1)


def test_launcher_original_independent_fp32_parameters():
    from scripts.gpu.v176_deferred_launch import parse_args,plan
    base=['--algorithm','matd3','--gpu-mode','single','--v196-fast-t4-profile',
          '--v197-vast-1gpu','--v196-batched-critics','--v199-independent-bmm',
          '--replay-backend','cuda_compact_fp16','--episodes','11000']
    a=parse_args(base)
    assert not a.parameter_sharing
    cmd=plan(a,'matd3',Path('/tmp/v199_test_original_independent'),'test')['training_command']
    assert '--independent-bmm' in cmd
    assert cmd[cmd.index('--lr-schedule')+1]=='constant'
    assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
    assert '--share-actor-parameters' not in cmd
    assert '--amp-fp16' not in cmd
    with pytest.raises(SystemExit):parse_args(base+['--parameter-sharing'])
    with pytest.raises(SystemExit):parse_args(base+['--v196-amp-fp16'])


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),reason='CUDA BF16 unsupported')
def test_bf16_cuda_smoke_is_finite():
    torch.manual_seed(77)
    m=IndependentBMMMASAC(config(),21,126,'cuda:0')
    m.enable_amp_bf16()
    data={k:v.cuda() for k,v in transitions().items()}
    result=m.update(data)
    assert all(math.isfinite(float(v)) for v in result.values())
