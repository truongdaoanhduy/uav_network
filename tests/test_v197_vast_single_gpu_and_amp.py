"""V197 targeted regressions: 1-GPU Vast, 2-GPU compatibility, and AMP optimizer cadence."""
from pathlib import Path
from types import SimpleNamespace
import math
import pytest
import torch

from scripts.gpu.v197_device_topology import resolve_gpu_topology
from scripts.gpu import v176_deferred_launch as launch
from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
from scripts.gpu.v196_fused_optimizer import enable_fused_adam
from uav_network.algorithms.configuration.loader import load_learner_config


def test_topology_explicit_and_auto_fail_closed():
    assert resolve_gpu_topology('auto',gpu_count=1)==resolve_gpu_topology('single',gpu_count=1)
    assert resolve_gpu_topology('auto',gpu_count=2)==resolve_gpu_topology('dual',gpu_count=2)
    assert resolve_gpu_topology('dual',gpu_count=2)['learner_device']=='cuda:1'
    with pytest.raises(RuntimeError,match='Dual-GPU'):
        resolve_gpu_topology('dual',gpu_count=1)
    with pytest.raises(RuntimeError,match='CUDA'):
        resolve_gpu_topology('auto',gpu_count=0)
    with pytest.raises(ValueError):resolve_gpu_topology('invalid',gpu_count=1)


def _flags(tmp_path,mode):
    return ['--algorithm','matd3','--v196-fast-t4-profile','--replay-backend','cuda_compact_fp16',
            '--parameter-sharing','--gpu-mode',mode,'--offline-ok','--runs-dir',str(tmp_path)]


def test_single_gpu_launcher_child_and_v196_legacy_dual(tmp_path):
    a=launch.parse_args(_flags(tmp_path,'single'))
    assert (a.gpu_mode,a.world_device,a.learner_device)==('single','cuda:0','cuda:0')
    p=launch.plan(a,'matd3',tmp_path/'single','single')
    cmd=p['training_command']
    assert cmd[cmd.index('--learner-device')+1]=='cuda:0'
    assert p['post_training_command'][-1]=='cuda:0'
    assert p['v196_replay_capacity']==1024000
    assert p['gpu_mode']=='single'
    with pytest.raises(SystemExit):
        launch.parse_args([*_flags(tmp_path,'single'),'--learner-device','cuda:1'])
    old=launch.parse_args(['--algorithm','matd3','--v196-fast-t4-profile',
        '--replay-backend','cuda_compact_fp16','--parameter-sharing','--offline-ok','--learner-device','cuda:1'])
    assert old.gpu_mode=='dual' and old.learner_device=='cuda:1'


def test_vast_12g_profile_capacity_and_child_budget(tmp_path):
    from scripts.gpu.v196_cuda_compact_replay import compact_bytes
    args=launch.parse_args([*_flags(tmp_path,'single'),'--v197-vast-1gpu'])
    assert args.replay_capacity==524288
    assert 3.6 < compact_bytes(args.replay_capacity,args.envs)/2**30 < 3.8
    cmd=launch.plan(args,'matd3',tmp_path/'vast','vast')['training_command']
    assert cmd[cmd.index('--replay-capacity')+1]=='524288'
    assert '--v197-single-gpu-compact' in cmd
    assert args.learner_device=='cuda:0'
    with pytest.raises(SystemExit):
        launch.parse_args([*_flags(tmp_path,'dual'),'--v197-vast-1gpu'])
    with pytest.raises(SystemExit):
        launch.parse_args(['--algorithm','matd3','--v197-vast-1gpu'])


def test_unreduced_million_replay_fails_closed_on_vast_12g(monkeypatch,tmp_path):
    args=launch.parse_args(_flags(tmp_path,'single'))
    args.execute=True
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda *_: (int(11.4*2**30),12*2**30))
    with pytest.raises(MemoryError,match='cannot fit'):
        launch.disk_preflight(args)


def test_auto_detects_one_gpu(monkeypatch,tmp_path):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    a=launch.parse_args(_flags(tmp_path,'auto'))
    assert a.gpu_mode=='single' and a.learner_device=='cuda:0'


def _cfg():
    c=load_learner_config(Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    c.matd3.hidden_sizes=[16,16]
    c.masac.hidden_sizes=[16,16]
    return c


def _batch(device='cpu'):
    obs=torch.randn((8,6,553),device=device)*.01
    obs[:,:,9]=1.
    nex=obs.clone()
    nex[:,:,6]+=.001
    return dict(observation=obs,next_observation=nex,state=obs.reshape(8,-1),
                next_state=nex.reshape(8,-1),continuous=torch.zeros(8,6,2,device=device),
                reward=torch.ones(8,device=device),terminated=torch.zeros(8,device=device))


class _CountingScaler:
    def __init__(self):self.updates=0;self.steps=0
    def scale(self,loss):return loss
    def step(self,opt):self.steps+=1;opt.step()
    def update(self):self.updates+=1


@pytest.mark.parametrize('cls,cycles,expected_steps',[(SharedActorBatchedCriticMATD3,2,[6,13]),
                                                      (SharedActorBatchedCriticMASAC,2,[7,14])])
def test_amp_scaler_update_once_per_learner_iteration_cpu_mock(cls,cycles,expected_steps):
    torch.manual_seed(44)
    model=cls(_cfg(),553,3318,'cpu')
    scaler=_CountingScaler()
    model._v196_grad_scaler=scaler
    data=_batch()
    for i in range(cycles):
        out=model.update(data)
        assert scaler.updates==i+1
        assert scaler.steps==expected_steps[i]
        assert all(math.isfinite(float(v)) for v in out.values())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires a real CUDA GPU')
@pytest.mark.parametrize('cls', [SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC])
def test_real_cuda0_compact_replay_fused_adam_fp16_two_updates(cls):
    torch.manual_seed(44)
    device='cuda:0'
    model=cls(_cfg(),553,3318,device)
    assert enable_fused_adam(model)==(8 if cls is SharedActorBatchedCriticMASAC else 7)
    model.enable_amp_fp16()
    replay=CudaCompactReplay(256,(6,553),3318,device=device,envs=8,final_capacity=32)
    for i in range(4):
        b=_batch(device)
        if i==1:b['observation'][0,:,6]+=1
        a=SimpleNamespace(continuous=b['continuous'],destination=torch.zeros(8,6,device=device,dtype=torch.int64))
        replay.add_batch(b['observation'],b['state'],a,b['reward'],b['next_observation'],b['next_state'],b['terminated'])
    for _ in range(2):
        out=model.update(replay.sample(16,target_device=device))
        assert all(math.isfinite(float(v)) for v in out.values())
    torch.cuda.synchronize()
    assert model._v196_grad_scaler.get_scale()>0
    assert replay.device==torch.device('cuda:0')
    del model,replay
