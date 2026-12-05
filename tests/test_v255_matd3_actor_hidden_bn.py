"""V255 MATD3 x2 hidden BN behavioral and regression contracts."""
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3
from uav_network.algorithms.baselines.matd3_actor_bn import MATD3ActorBN
from uav_network.algorithms.baselines.matd3_actor_hidden_bn import MATD3ActorHiddenBN
from uav_network.algorithms.configuration.loader import load_learner_config

CFG = Path('configs/learners/v85_canonical_matd3_masac_baseline.yaml')


def construct(cls, device="cpu", hidden=(256,256)):
    cfg = load_learner_config(CFG)
    cfg.matd3.hidden_sizes = list(hidden)
    return cls(cfg, observation_dim=553, state_dim=553*6, device=device)


def sample(n, device="cpu"):
    torch.manual_seed(211 + n)
    x = torch.randn(n, 6, 553, device=device)
    y = torch.randn(n, 6, 553, device=device)
    x[..., 9] = y[..., 9] = 1.0
    # Compact3 local routing mask tail [SILENT, GCS, PEER].
    x[..., -3:] = y[..., -3:] = torch.tensor([0., 1., 0.], device=device)
    return dict(observation=x, next_observation=y,
                state=x.reshape(n, -1), next_state=y.reshape(n, -1),
                continuous=torch.rand(n, 6, 2, device=device)*2-1,
                reward=torch.randn(n, device=device),
                terminated=torch.zeros(n, device=device))


def check_architecture(actor):
    assert [type(x) for x in actor] == [
        nn.Linear, nn.BatchNorm1d, nn.ReLU,
        nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Linear,
    ]
    assert [x.out_features for x in actor if isinstance(x, nn.Linear)] == [256, 256, 2]
    assert [x.num_features for x in actor if isinstance(x, nn.BatchNorm1d)] == [256, 256]
    assert len([x for x in actor if isinstance(x, (nn.BatchNorm1d, nn.LayerNorm))]) == 2


def test_v255_actor_exact_architecture_init_and_unmodified_critics():
    torch.manual_seed(44)
    vanilla = construct(CanonicalContinuousMATD3)
    torch.manual_seed(44)
    two_bn = construct(MATD3ActorHiddenBN)
    assert len(two_bn.actors) == len(vanilla.actors) == 6
    for plain, new in zip(vanilla.actors, two_bn.actors):
        check_architecture(new)
        for ip, ib in ((0, 0), (2, 3), (4, 6)):
            torch.testing.assert_close(plain[ip].weight, new[ib].weight, rtol=0, atol=0)
            torch.testing.assert_close(plain[ip].bias, new[ib].bias, rtol=0, atol=0)
    for attr in ('critics_q1','critics_q2','target_q1','target_q2'):
        for k, t in getattr(vanilla,attr).state_dict().items():
            torch.testing.assert_close(t, getattr(two_bn,attr).state_dict()[k], atol=0, rtol=0)
    assert not any(isinstance(m,nn.BatchNorm1d) for q in two_bn.critics_q1 for m in q.modules())
    assert all(not v.requires_grad for v in two_bn.target_actors.parameters())
    assert not two_bn.target_actors.training


def test_v255_bn_updates_only_actor_steps_and_not_rollout_or_target():
    bn = construct(MATD3ActorHiddenBN)
    b = sample(4)
    assert 'actor_loss' not in bn.update(b)
    for a in bn.actors:
        assert [int(a[i].num_batches_tracked) for i in (1,4)] == [0,0]
    assert 'actor_loss' in bn.update(b)
    assert bn.updates == 2
    for a in bn.actors:
        assert [int(a[i].num_batches_tracked) for i in (1,4)] == [1,1]
        for i in (1,4):
            assert torch.isfinite(a[i].running_mean).all()
            assert torch.isfinite(a[i].running_var).all()
            assert (a[i].running_var > 0).all()
    # Individual observation must work without leaking BN stats.
    x = sample(1)['observation']
    prev = [{k:v.clone() for k,v in a.named_buffers()} for a in bn.actors]
    bn.start_eval_diagnostics()
    act = bn.act_batch(x, deterministic=True, return_tensors=True)
    d = bn.end_eval_diagnostics()
    assert act.continuous.shape == (1,6,2)
    assert act.continuous.isfinite().all()
    assert (act.continuous.abs() <= 1).all()
    assert d['bn_num_batches'] == [[1,1]]*6
    assert d['target_buffers_equal'] and d['nonfinite']==0 and d['live_axes']==12
    for old,a in zip(prev,bn.actors):
        for key,value in a.named_buffers():
            torch.testing.assert_close(old[key],value,rtol=0,atol=0)
    # Pure target inference must preserve running stats.
    oldtarget = [{k:v.clone() for k,v in a.named_buffers()} for a in bn.target_actors]
    with torch.no_grad():
        for target in bn.target_actors:
            target(torch.randn(1,553))
    for old,a in zip(oldtarget,bn.target_actors):
        for key,value in a.named_buffers():
            torch.testing.assert_close(old[key],value,rtol=0,atol=0)
    # Training on two more critic steps must only advance buffers once (delayed update d=2).
    assert 'actor_loss' not in bn.update(b)
    assert 'actor_loss' in bn.update(b)
    assert all([int(a[i].num_batches_tracked) for i in (1,4)] == [2,2] for a in bn.actors)
    assert all(torch.equal(v,bn.target_actors.get_buffer(k)) for k,v in bn.actors.named_buffers())


def test_v255_bn_checkpoint_roundtrip_and_strict_formats(tmp_path):
    bn = construct(MATD3ActorHiddenBN)
    bn.update(sample(4)); bn.update(sample(4))
    x=sample(1)['observation']
    a=bn.act_batch(x, deterministic=True, return_tensors=True).continuous
    path=tmp_path/'actor_hidden_bn.pt';bn.save(path)
    loaded=MATD3ActorHiddenBN.load(path)
    b=loaded.act_batch(x, deterministic=True, return_tensors=True).continuous
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert loaded.updates == bn.updates
    with pytest.raises(ValueError,match='checkpoint format'):
        CanonicalContinuousMATD3.load(path)
    with pytest.raises(ValueError,match='checkpoint format'):
        MATD3ActorBN.load(path)


def test_v255_bn_batch1_actor_update_preflight_without_side_effects():
    bn=construct(MATD3ActorHiddenBN)
    bn.update(sample(4))
    with pytest.raises(ValueError,match='at least two'):
        bn.update(sample(1))
    assert bn.updates==1


def test_v255_invalid_hidden_depth_rejected():
    with pytest.raises(ValueError,match='exactly two hidden'):
        construct(MATD3ActorHiddenBN,hidden=(256,))


@pytest.mark.parametrize('args,msg',[
    (['--algorithm','masac','--baseline-mode','canonical_continuous','--matd3-actor-hidden-bn'], 'MATD3 Actor BN requires'),
    (['--algorithm','matd3','--baseline-mode','hybrid','--matd3-actor-hidden-bn'], 'MATD3 Actor BN requires'),
    (['--algorithm','matd3','--baseline-mode','canonical_continuous','--matd3-actor-hidden-bn','--matd3-actor-bn'], 'only one'),
    (['--algorithm','matd3','--baseline-mode','canonical_continuous','--matd3-actor-hidden-bn','--batch-size','1'], 'MATD3 Actor BN requires'),
])
def test_v255_cli_rejects_invalid_modes_before_running(args,msg,tmp_path):
    cmd=[sys.executable,'scripts/gpu/run_v81_real_rollout.py',*args,'--output',str(tmp_path/'never.json')]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
    assert p.returncode != 0
    assert msg in p.stderr
    assert not (tmp_path/'never.json').exists()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Vast CUDA only')
def test_v255_real_gpu_actor_critic_update_and_1row_rollout():
    bn=construct(MATD3ActorHiddenBN,device='cuda:0')
    b=sample(256,'cuda:0')
    assert 'actor_loss' not in bn.update(b)
    assert 'actor_loss' in bn.update(b)
    x=sample(1,'cuda:0')['observation']
    bn.start_eval_diagnostics()
    a=bn.act_batch(x,deterministic=True,return_tensors=True)
    assert a.continuous.is_cuda and torch.isfinite(a.continuous).all()
    d=bn.end_eval_diagnostics()
    assert d['target_buffers_equal'] and d['nonfinite']==0


def test_v255_all_inactive_one_world_is_finite_and_diagnostics_safe():
    bn=construct(MATD3ActorHiddenBN)
    one=sample(1)['observation']
    one[...,9]=0.0
    bn.start_eval_diagnostics()
    act=bn.act_batch(one,deterministic=True,return_tensors=True)
    diag=bn.end_eval_diagnostics()
    assert torch.equal(act.continuous,torch.zeros_like(act.continuous))
    assert diag['live_axes']==0 and diag['sat_pct']==0.0
    assert diag['outside_unit_disk_pct']==0.0 and diag['nonfinite']==0
    assert diag['bn_num_batches']==[[0,0]]*6
    exp=bn.act_batch(one,deterministic=False,return_tensors=True)
    assert torch.isfinite(exp.continuous).all()
    assert torch.equal(exp.continuous,torch.zeros_like(exp.continuous))
    assert all(int(a[1].num_batches_tracked)==0 and int(a[4].num_batches_tracked)==0 for a in bn.actors)
