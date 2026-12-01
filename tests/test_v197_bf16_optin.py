"""V197 BF16 is opt-in; architecture / FP16 / CPU baseline unchanged."""
from pathlib import Path
import pytest
import torch
from scripts.gpu import v176_deferred_launch as launch
from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
from uav_network.algorithms.configuration.loader import load_learner_config


def _flags(tmp_path,extra=()):
    return ['--algorithm','matd3','--parameter-sharing','--v196-fast-t4-profile',
           '--v197-vast-1gpu','--gpu-mode','single','--replay-backend','cuda_compact_fp16',
           '--v196-batched-critics','--offline-ok','--runs-dir',str(tmp_path),*extra]


def _cfg():
    return load_learner_config(Path(__file__).resolve().parents[1]/
                               'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')


def test_bf16_enabled_launcher_and_child_forwarding(tmp_path):
    a=launch.parse_args(_flags(tmp_path,['--v197-amp-bf16']))
    assert a.v197_amp_bf16 is True
    assert a.v196_amp_fp16 is False
    d=launch.plan(a,'matd3',tmp_path/'run','bf16')
    assert d['v197_amp_bf16'] is True
    assert '--amp-bf16' in d['training_command']
    assert '--amp-fp16' not in d['training_command']
    b=launch.parse_args(_flags(tmp_path))
    assert '--amp-bf16' not in launch.plan(b,'matd3',tmp_path/'default','default')['training_command']


def test_bf16_cannot_mix_with_fp16_or_disable_batched(tmp_path):
    with pytest.raises(SystemExit):
        launch.parse_args(_flags(tmp_path,['--v197-amp-bf16','--v196-amp-fp16']))
    with pytest.raises(SystemExit):
        launch.parse_args(['--algorithm','matd3','--v197-amp-bf16','--offline-ok'])
    with pytest.raises(SystemExit):
        launch.parse_args(['--algorithm','matd3','--parameter-sharing','--v196-fast-t4-profile',
          '--v197-vast-1gpu','--gpu-mode','single','--replay-backend','cuda_compact_fp16',
          '--v197-amp-bf16','--offline-ok','--runs-dir',str(tmp_path)])


@pytest.mark.parametrize('cls',[SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC])
def test_bf16_refuses_cpu_without_changing_float_mode(cls):
    model=cls(_cfg(),553,3318,'cpu')
    with pytest.raises(RuntimeError,match='CUDA'):
        model.enable_amp_bf16()
    assert not getattr(model,'_v197_amp_bf16',False)
    assert not getattr(model,'_v196_amp_fp16',False)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason='Needs BF16-capable CUDA GPU')
@pytest.mark.parametrize('cls',[SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC])
def test_bf16_real_gpu_no_scaler_and_mutual_exclusion(cls):
    torch.manual_seed(44)
    model=cls(_cfg(),553,3318,'cuda:0')
    assert model.enable_amp_bf16()
    assert not getattr(model,'_v196_grad_scaler',None)
    with pytest.raises(RuntimeError,match='mutually exclusive'):
        model.enable_amp_fp16()
    obs=torch.randn(5,6,553,device='cuda:0')*.03
    obs[:,:,9]=1.
    sample=dict(observation=obs,next_observation=obs.clone(),state=obs.reshape(5,-1),
                next_state=obs.reshape(5,-1).clone(),continuous=torch.zeros(5,6,2,device='cuda:0'),
                reward=torch.ones(5,device='cuda:0'),terminated=torch.zeros(5,device='cuda:0'))
    for _ in range(2):
        result=model.update(sample)
        assert all(torch.isfinite(torch.tensor(v)).item() for v in result.values())
    torch.cuda.synchronize()
