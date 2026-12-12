"""V289: Zhang hybrid MATD3 uses Linear/BN/ReLU x2, no critic or output BN."""
import json
import subprocess
from pathlib import Path
import pytest
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]


def _learner(device='cpu'):
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV289HiddenBNMATD3
    config=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
    return ZhangV289HiddenBNMATD3(config,observation_dim=95,state_dim=570,device=device)


def _obs(batch,device):
    x=torch.zeros(batch,6,95,dtype=torch.float32,device=device)
    x[:,:,0:2]=torch.rand(batch,6,2,device=device)
    x[:,:,9]=1.  # alive
    x[:,:,52:92]=1.  # unseen buildings padded
    x[:,:,92]=1.  # SILENT legal
    return x


def _batch(n,device):
    obs=_obs(n,device)
    nxt=_obs(n,device)
    return dict(observation=obs,next_observation=nxt,
                state=obs.reshape(n,570),next_state=nxt.reshape(n,570),
                continuous=torch.zeros(n,6,2,device=device),
                destination=torch.zeros(n,6,device=device,dtype=torch.long),
                reward=torch.zeros(n,device=device),terminated=torch.zeros(n,device=device))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_exact_actor_architecture_and_critics_unchanged(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    model=_learner(device)
    for actor in model.actors:
        assert [type(x) for x in actor]==[nn.Linear,nn.BatchNorm1d,nn.ReLU,nn.Linear,
                                         nn.BatchNorm1d,nn.ReLU,nn.Linear]
        assert actor[0].in_features==95 and actor[0].out_features==256
        assert actor[3].in_features==256 and actor[3].out_features==256
        assert actor[-1].out_features==5  # raw force XY(2) + network logits(3)
        assert not any(isinstance(x,nn.BatchNorm1d) for x in actor[-1:])
        assert not actor.training  # rollout must always use running stats
    assert all(not any(isinstance(x,nn.BatchNorm1d) for x in m.modules())
               for m in list(model.critics_q1)+list(model.critics_q2))
    assert all(not target.training for target in model.target_actors)
    assert model.checkpoint_format.startswith('v289_')
    assert model.baseline_mode=='v289_zhang_reward_actor_hidden_bn'


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_rollout_heldout_and_target_bn_do_not_update_stats(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    model=_learner(device)
    model.actors.train()  # adversarial caller; act_batch must force eval
    n0=[(int(a[1].num_batches_tracked),int(a[4].num_batches_tracked)) for a in model.actors]
    x=_obs(16,device)
    a=model.act_batch(x,deterministic=True,return_tensors=True)
    b=model.act_batch(x,deterministic=True,return_tensors=True)
    torch.testing.assert_close(a.continuous,b.continuous)
    assert torch.equal(a.destination,b.destination)
    assert n0==[(int(a[1].num_batches_tracked),int(a[4].num_batches_tracked)) for a in model.actors]
    assert all(not a.training for a in model.actors)
    assert all(not a.training for a in model.target_actors)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_bn_train_only_actor_gradient_and_target_running_stats_synced(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('No CUDA')
    model=_learner(device)
    b=_batch(16,device)
    original=[[a[1].running_mean.clone(),a[4].running_mean.clone()] for a in model.actors]
    first=model.update(b)
    assert 'actor_loss' not in first
    assert all(int(a[1].num_batches_tracked)==0 for a in model.actors)
    second=model.update(b)
    assert 'actor_loss' in second and torch.isfinite(torch.tensor(second['actor_loss']))
    assert 'motion_saturation_fraction' in second
    assert all(int(a[1].num_batches_tracked)==1 and int(a[4].num_batches_tracked)==1 for a in model.actors)
    assert all(not a.training for a in model.actors+model.target_actors)
    for actor,target,prev in zip(model.actors,model.target_actors,original):
        assert not torch.equal(actor[1].running_mean,prev[0])
        assert not torch.equal(actor[4].running_mean,prev[1])
        for i in (1,4):
            for k in ('running_mean','running_var','num_batches_tracked'):
                torch.testing.assert_close(getattr(actor[i],k),getattr(target[i],k))
    model.update(b)
    assert all(int(a[1].num_batches_tracked)==1 for a in model.actors)
    out=model.act_batch(_obs(1,device),deterministic=True,return_tensors=True)
    assert torch.isfinite(out.continuous).all()


def test_checkpoint_roundtrip_and_reject_legacy_checkpoint(tmp_path):
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import (ZhangV289HiddenBNMATD3,ZhangV288AlignedRewardMATD3)
    model=_learner('cpu')
    model.update(_batch(8,'cpu'));model.update(_batch(8,'cpu'))
    x=_obs(3,'cpu')
    before=model.act_batch(x,deterministic=True,return_tensors=True)
    path=tmp_path/'bn.pt';model.save(path)
    restored=ZhangV289HiddenBNMATD3.load(path,device='cpu')
    after=restored.act_batch(x,deterministic=True,return_tensors=True)
    torch.testing.assert_close(before.continuous,after.continuous)
    assert torch.equal(before.destination,after.destination)
    assert restored.checkpoint_format != ZhangV288AlignedRewardMATD3.checkpoint_format
    with pytest.raises(ValueError):
        ZhangV288AlignedRewardMATD3.load(path,device='cpu')


def test_launcher_keeps_v288_architecture_as_baseline():
    from scripts.gpu.run_v289_zhang_actor_hidden_bn import build_command
    from scripts.gpu.run_v288_zhang_reward_aligned import build_command as base
    opts=['--algorithm','matd3','--output','/tmp/sample.json']
    cmd=build_command(opts)
    assert '--zhang-actor-hidden-bn-v289' in cmd
    assert '--zhang-actor-hidden-bn-v289' not in base(opts)
    assert '--zhang-reward-align-v288' in cmd


def test_v289_cpu_train_and_heldout(tmp_path):
    from scripts.gpu.run_v289_zhang_actor_hidden_bn import build_command
    output=tmp_path/'v289_cpu.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','6',
        '--horizon','10','--batch-size','8','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(output)])
    proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=150)
    assert proc.returncode==0,proc.stderr[-2500:]+proc.stdout[-1000:]
    j=json.loads(output.read_text())
    assert j['status']=='V84_ROLLOUT_COMPLETED' and j['integration_pass']
    assert j['actor_observation_dim']==95 and j['zhang_actor_hidden_bn_v289']
    assert j['actor_architecture']=='linear_bn_relu_linear_bn_relu_linear_xy_tanh_comm_logits'
    assert j['algorithm_variant']=='v289_zhang_reward_hidden_bn_95d_matd3_learned_comm'
    assert j['updates']>0 and j['heldout_evaluation']['completed_episodes']==2
    assert j['shield_mode']=='DISABLED_ZHANG_REWARD_PENALTY'


def test_one_row_actor_update_rejected_but_single_row_inference_allowed():
    model=_learner('cpu')
    b=_batch(1,'cpu')
    assert torch.isfinite(model.act_batch(b['observation'],deterministic=True,
                       return_tensors=True).continuous).all()
    assert 'actor_loss' not in model.update(b)
    with pytest.raises(ValueError,match='batch_size >= 2'):
        model.update(b)
    assert model.updates==1


def test_v289_checkpoint_does_not_modify_v288_plain_architecture():
    from uav_network.algorithms.configuration.loader import load_learner_config
    from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import ZhangV288AlignedRewardMATD3
    cfg=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
    control=ZhangV288AlignedRewardMATD3(cfg,95,570,device='cpu')
    assert all(not any(isinstance(x,nn.BatchNorm1d) for x in a.modules())
               for a in control.actors)
    assert [type(x) for x in control.actors[0]]==[
        nn.Linear,nn.ReLU,nn.Linear,nn.ReLU,nn.Linear]
