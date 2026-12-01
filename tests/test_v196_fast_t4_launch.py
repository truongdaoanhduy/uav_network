"""V196 isolated T4x2 experimental profile, not a silent modification to V195."""
from __future__ import annotations
from pathlib import Path
import pytest
import torch
from scripts.gpu import v176_deferred_launch as launch
from scripts.gpu.v196_cuda_compact_replay import compact_bytes
from scripts.gpu.v196_fused_optimizer import enable_fused_adam


def fast_flags(extra=None):
 return ['--algorithm','matd3','--v196-fast-t4-profile','--v196-fused-adam',
         '--replay-backend','cuda_compact_fp16','--parameter-sharing',
         '--offline-ok','--world-device','cuda:0','--learner-device','cuda:1',
         *(extra or [])]


def test_fast_plan_has_correct_real_learner_command(tmp_path):
 a=launch.parse_args([*fast_flags(), '--runs-dir',str(tmp_path)])
 assert (a.episodes,a.envs,a.batch_size,a.replay_capacity,a.updates_per_step,a.learning_starts)==(11000,1024,2048,1024000,4,131072)
 assert not a.dual_gpu_pooled_eval
 d=launch.plan(a,'matd3',tmp_path/'v196_demo','v196dry')
 cmd=d['training_command']
 for flag,value in [('envs','1024'),('batch-size','2048'),('replay-capacity','1024000'),('replay-backend','cuda_compact_fp16'),('episodes','11000'),('world-device','cuda:0'),('learner-device','cuda:1'),('updates-per-step','4')]:
  assert cmd[cmd.index('--'+flag)+1]==value
 for f in ('--fast-t4-profile','--fused-adam','--share-actor-parameters','--episode-raw-logging','--deferred-actor-every-vector-steps'):
  assert f in cmd
 assert d['post_training_pool_command'] is None
 assert d['post_training']['comparison_paired']
 assert d['post_training']['test_episodes_best_only']==1000
 assert d['v196_critic_variant']=='six_independent_twin_critics_unchanged'
 assert d['v196_storage_dtype']=='fp16_observation_fp32_training'
 assert 'cuda_compact_fp16' in d['tracking_command']


def test_legacy_v195_budget_unchanged(tmp_path):
 a=launch.parse_args(['--algorithm','matd3','--offline-ok','--runs-dir',str(tmp_path)])
 assert (a.episodes,a.envs,a.batch_size,a.replay_capacity)==(20000,4096,8192,500000)
 assert not a.v196_fast_t4_profile
 p=launch.plan(a,'matd3',tmp_path/'legacy','legacy')
 assert '--fast-t4-profile' not in p['training_command']
 assert p['post_training_pool_command'] is None
 assert p['replay_backend']=='cpu_ram'


@pytest.mark.parametrize('extra',[['--episodes','9999'],['--episodes','12001'],['--envs','4096'],
 ['--batch-size','8192'],['--learner-device','cuda:0'],['--world-device','cuda:1'],
 ['--dual-gpu-pooled-eval'],['--replay-backend','cpu_ram']])
def test_fast_scope_fail_closed(extra):
 with pytest.raises(SystemExit):launch.parse_args(fast_flags(extra))


def test_profile_rejects_cuda_without_flag_and_extra_optimizer():
 with pytest.raises(SystemExit):launch.parse_args(['--algorithm','matd3','--replay-backend','cuda_compact_fp16'])
 with pytest.raises(SystemExit):launch.parse_args(['--algorithm','matd3','--v196-fused-adam'])


def test_cuda_requirement_before_training(monkeypatch,tmp_path):
 a=launch.parse_args([*fast_flags(['--execute']),'--runs-dir',str(tmp_path)])
 monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
 monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
 with pytest.raises(RuntimeError,match='BOTH CUDA'):
  launch.disk_preflight(a)
 assert not list(tmp_path.iterdir())


def test_fused_adam_refuses_cpu(monkeypatch):
 obj=type('M',(),{'device':'cpu'})()
 with pytest.raises(RuntimeError,match='CUDA'):
  enable_fused_adam(obj)


def test_t4_gpu1_memory_budget():
 x=compact_bytes(1024000,1024)
 assert x>6*2**30
 assert x+4*2**30<16*2**30


def test_v196_amp_optin_launcher_is_off_by_default_and_on_only_with_bmm(tmp_path):
    a=launch.parse_args([*fast_flags(['--v196-batched-critics','--v196-amp-fp16']),
                         '--runs-dir',str(tmp_path)])
    p=launch.plan(a,'matd3',tmp_path/'withamp','id196')
    assert a.v196_amp_fp16 is True
    assert p['v196_amp_fp16'] is True
    assert '--amp-fp16' in p['training_command']
    assert '--batched-critics' in p['training_command']
    assert p['post_training_pool_command'] is None
    b=launch.parse_args([*fast_flags(),'--runs-dir',str(tmp_path)])
    assert b.v196_amp_fp16 is False
    assert '--amp-fp16' not in launch.plan(b,'matd3',tmp_path/'without','id197')['training_command']
    with pytest.raises(SystemExit):
        launch.parse_args([*fast_flags(['--v196-amp-fp16'])])
    with pytest.raises(SystemExit):
        launch.parse_args(['--algorithm','matd3','--v196-amp-fp16','--offline-ok'])


def test_amp_cuda_only_raises_on_cpu_and_never_affects_baseline():
    from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC
    from uav_network.algorithms.configuration.loader import load_learner_config
    from pathlib import Path
    def cfg():
        c=load_learner_config(Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
        c.matd3.hidden_sizes=[16,16];c.masac.hidden_sizes=[16,16];return c
    for cls in (SharedActorBatchedCriticMATD3,SharedActorBatchedCriticMASAC):
        m=cls(cfg(),553,3318,'cpu')
        with pytest.raises(RuntimeError,match='CUDA'):
            m.enable_amp_fp16()
        assert not getattr(m,'_v196_amp_fp16',False)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count()<2,reason='Requires two actual CUDA cards')
def test_v196_cuda_fused_amp_forward_backward_on_gpu1():
    from scripts.gpu.v196_batched_critics import SharedActorBatchedCriticMATD3
    from scripts.gpu.v196_fused_optimizer import enable_fused_adam
    from uav_network.algorithms.configuration.loader import load_learner_config
    from pathlib import Path
    c=load_learner_config(Path(__file__).resolve().parents[1]/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    c.matd3.hidden_sizes=[16,16]
    m=SharedActorBatchedCriticMATD3(c,553,3318,'cuda:1')
    assert enable_fused_adam(m)==7
    m.enable_amp_fp16()
    torch.manual_seed(44)
    obs=torch.randn(4,6,553,device='cuda:1')*.1
    obs[:,:,9]=1.
    nxt=obs.clone()
    b={'observation':obs,'next_observation':nxt,
       'state':obs.reshape(4,-1),'next_state':nxt.reshape(4,-1),
       'continuous':torch.zeros(4,6,2,device='cuda:1'),
       'reward':torch.tensor([1.,-1.,.2,.3],device='cuda:1'),
       'terminated':torch.zeros(4,device='cuda:1')}
    for step in range(2):
        x=m.update({k:v.to('cuda:1') for k,v in b.items()})
        assert all(torch.isfinite(torch.tensor(y)).item() for y in x.values())
    assert m._v196_grad_scaler.is_enabled()
