"""V294 source-grounded BenchMARL MADDPG -> TD3/MATD3 parity and DDPG head-init.

Reference contracts: BenchMARL maddpg.py DDPGLoss, TanhDelta;
Fujimoto TD3.py clipped double-Q, delayed actor, target smoothing;
Ackermann MATD3 Alg.1 per-agent double centralized critics;
Lillicrap DDPG ICLR'16 supplementary ±3e-3 final-layer initializer.
"""
from __future__ import annotations
import json,subprocess
from pathlib import Path
import pytest
import torch
from torch import nn
from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import (
  ZhangV293SmallerSceneMATD3, ZhangV294DDPGSmallHeadMATD3
)
from uav_network.algorithms.configuration.loader import load_learner_config

ROOT=Path(__file__).resolve().parents[1]

def learner(cls=ZhangV294DDPGSmallHeadMATD3,seed=44,device='cpu'):
    torch.manual_seed(seed)
    cfg=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
    return cls(cfg,observation_dim=95,state_dim=570,device=device)


def obs(n=16,device='cpu'):
    x=torch.rand(n,6,95,device=device)
    x[...,9]=1.0
    x[...,52:92]=1.0
    x[...,-3:]=torch.tensor([1.,1.,1.],device=device)
    return x


def batch(n=16,device='cpu'):
    o=obs(n,device);p=obs(n,device)
    return dict(observation=o,next_observation=p,state=o.reshape(n,-1),
       next_state=p.reshape(n,-1), continuous=torch.zeros(n,6,2,device=device),
       destination=torch.zeros(n,6,device=device,dtype=torch.long),
       reward=torch.arange(n,device=device,dtype=torch.float32)/n,
       terminated=torch.zeros(n,device=device))


def test_v294_init_differs_only_in_ddpg_heads_and_targets_sync():
    legacy=learner(ZhangV293SmallerSceneMATD3)
    variant=learner(ZhangV294DDPGSmallHeadMATD3)
    assert variant.checkpoint_format != legacy.checkpoint_format
    assert variant.baseline_mode != legacy.baseline_mode
    assert variant.num_uavs==6 and len(variant.actors)==6
    assert len(variant.critics_q1)==len(variant.critics_q2)==6
    assert len(variant.target_q1)==len(variant.target_q2)==6
    assert variant.policy_delay==2 and variant.target_noise_std==.2
    assert variant.target_noise_clip==.5 and variant.tau==.005
    assert variant.gamma==.99
    for i in range(6):
        v=variant.actors[i];b=legacy.actors[i]
        assert [type(k) for k in v]==[nn.Linear,nn.BatchNorm1d,nn.ReLU,
                                      nn.Linear,nn.BatchNorm1d,nn.ReLU,nn.Linear]
        assert v[-1].out_features==5
        for x,y in zip(v[:-1].parameters(),b[:-1].parameters()):
            torch.testing.assert_close(x,y)
        # Keep categorical SILENT/GCS/PEER logits and BN running stats identical.
        torch.testing.assert_close(v[-1].weight[2:],b[-1].weight[2:])
        torch.testing.assert_close(v[-1].bias[2:],b[-1].bias[2:])
        for m in (v[-1].weight[:2],v[-1].bias[:2]):
            assert (m.detach().abs()<=.003).all()
        assert not torch.equal(v[-1].weight[:2],b[-1].weight[:2])
        for src,dst in ((v,variant.target_actors[i]),
                        (variant.critics_q1[i],variant.target_q1[i]),
                        (variant.critics_q2[i],variant.target_q2[i])):
            for a,bb in zip(src.state_dict().values(),dst.state_dict().values()):
                torch.testing.assert_close(a,bb)
        for cq in (variant.critics_q1[i],variant.critics_q2[i]):
            assert cq[-1].out_features==1
            assert cq[-1].weight.detach().abs().max()<=.003
            assert cq[-1].bias.detach().abs().max()<=.003
        # Verify independent Q networks, not weight sharing aliases.
        assert variant.critics_q1[i][-1].weight.data_ptr()!=variant.critics_q2[i][-1].weight.data_ptr()


def test_no_hard_clip_pretanh_and_small_initial_logits():
    v=learner();baseline=learner(ZhangV293SmallerSceneMATD3)
    o=obs(256)
    with torch.no_grad():
        a=torch.stack([v.actors[i](o[:,i])[:,:2] for i in range(6)],dim=1)
        b=torch.stack([baseline.actors[i](o[:,i])[:,:2] for i in range(6)],dim=1)
    assert a.abs().max()<.1,(a.abs().max(),b.abs().max())
    assert a.abs().mean()<b.abs().mean()
    # Lillicrap [-0.003,+0.003] is initialization, not clipping of z forever.
    with torch.no_grad():
        v.actors[0][-1].bias[0]=5.
        post=v.actors[0](o[:,0])[:,0]
    assert post.max()>4.5 and (torch.tanh(post).abs()>.99).all()


def test_policy_delay_one_update_one_step_and_bn_sync():
    v=learner();b=batch()
    actor_w=v.actors[0][-1].weight.detach().clone()
    target_w=v.target_actors[0][-1].weight.detach().clone()
    q_w=v.critics_q1[0][-1].weight.detach().clone()
    r1=v.update(b)
    assert v.updates==1 and 'actor_loss' not in r1
    torch.testing.assert_close(v.actors[0][-1].weight,actor_w)
    torch.testing.assert_close(v.target_actors[0][-1].weight,target_w)
    assert not torch.equal(v.critics_q1[0][-1].weight,q_w)
    assert all(int(a[1].num_batches_tracked)==0 for a in v.actors)
    r2=v.update(b)
    assert v.updates==2 and 'actor_loss' in r2
    assert all(int(a[1].num_batches_tracked)==1 for a in v.actors)
    for a,t in zip(v.actors,v.target_actors):
        for layer in (1,4):
            torch.testing.assert_close(a[layer].running_mean,t[layer].running_mean)
            torch.testing.assert_close(a[layer].running_var,t[layer].running_var)
    r3=v.update(b)
    assert v.updates==3 and 'actor_loss' not in r3
    assert all(int(a[1].num_batches_tracked)==1 for a in v.actors)


def test_td3_clipped_twin_q_and_terminated_no_bootstrap():
    v=learner();b=batch(n=8)
    # Set online Q networks to Q=0. Target Q1=-10,Q2=+10;
    # must use MIN(Q1,Q2) not mean, max or only Q1.
    with torch.no_grad():
        for i in range(6):
            for q in (v.critics_q1[i],v.critics_q2[i]):
                for p in q.parameters():p.zero_()
            for q,c in ((v.target_q1[i],-10.),(v.target_q2[i],10.)):
                for p in q.parameters():p.zero_()
                q[-1].bias.fill_(c)
    # Freeze critic optimizer to allow exact algebraic loss test.
    for opt in v.critic_opts:
        for g in opt.param_groups:g['lr']=0.
    b['reward']=torch.full((8,),2.)
    b['terminated'][:4]=1.
    r=v.update(b)
    expected=((torch.tensor([2.]*4+[2.-.99*10.]*4))**2).mean().item()*2
    assert abs(r['critic_loss']-expected)<1e-3,(r['critic_loss'],expected)


def test_reference_joint_target_action_range_and_discrete_legality():
    v=learner();b=batch(n=8)
    # Learnable XY 2D stays in [-1,1], while discrete communication remains
    # one-hot. Target smoothing has only XY Gaussian noise, NOT categorical.
    hooks=[];captured=[]
    for q in v.target_q1:
        hooks.append(q.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().clone())))
    try:v.update(b)
    finally:
        for h in hooks:h.remove()
    assert len(captured)==6
    for joint in captured:
        assert joint.shape==(8,600) # 570 observation +12 XY +18 comm
        xy=joint[:,570:582]
        disc=joint[:,582:].reshape(8,6,3)
        assert (xy.abs()<=1.).all()
        assert torch.equal(disc.sum(-1),torch.ones((8,6)))
        assert ((disc==0)|(disc==1)).all()


def test_v294_launcher_and_v293_untouched():
    from scripts.gpu.run_v294_matd3_ddpg_small_head import build_command as v294
    from scripts.gpu.run_v293_smaller_scenario import build_command as v293
    argv=['--algorithm','matd3','--output','/tmp/a.json']
    new=v294(argv);old=v293(argv)
    assert '--ddpg-small-head-v294' in new and '--ddpg-small-head-v294' not in old
    assert new[new.index('--scenario')+1]==old[old.index('--scenario')+1]
    with pytest.raises(ValueError):v294(argv+['--ddpg-small-head-v294'])


def test_v294_cpu_full_flow_and_heldout(tmp_path):
    from scripts.gpu.run_v294_matd3_ddpg_small_head import build_command
    out=tmp_path/'v294.json'
    cmd=build_command(['--algorithm','matd3','--allow-experimental-physics',
        '--world-device','cpu','--learner-device','cpu','--envs','2','--steps','6',
        '--horizon','10','--batch-size','8','--learning-starts','4','--replay-capacity','32',
        '--updates-per-step','1','--seed','44','--eval-episodes','2','--eval-seed','55',
        '--output',str(out)])
    p=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=170)
    assert p.returncode==0,p.stderr[-3600:]+p.stdout[-1200:]
    j=json.loads(out.read_text())
    assert j['status']=='V84_ROLLOUT_COMPLETED' and j['integration_pass']
    assert j['ddpg_small_head_v294'] and j['ddpg_small_head_init_range']==.003
    assert j['algorithm_variant']=='v294_matd3_ddpg_small_head_3e3'
    assert j['actor_observation_dim']==95 and j['world_params']['num_targets']==15
    assert j['world_params']['num_buildings']==10 and j['world_params']['num_blackouts']==3
    assert j['updates']>0 and j['heldout_evaluation']['completed_episodes']==2
    assert j['zhang_reward_no_shield'] and j['zhang_reward_align_v288']


def test_ab_comparator_rejects_mismatched_scene_or_seed():
    from scripts.gpu.compare_v294_with_v293 import compare
    p=ROOT/'docs/V293_SMALLER_SCENARIO/v293_gpu_e1024s100.json'
    d=json.loads(p.read_text())
    v=dict(d)
    v['ddpg_small_head_v294']=True
    v['ddpg_small_head_init_range']=.003
    result=compare(d,v)
    assert result['reward_and_scene_match'] and result['same_seed']==44
    broken=dict(v)
    broken['seed']=45
    with pytest.raises(ValueError,match='seed'):
        compare(d,broken)
    broken=dict(v)
    broken['world_params']=dict(v['world_params'],num_targets=99)
    with pytest.raises(ValueError,match='world_params'):
        compare(d,broken)
