"""V202 exact-FP32 storage: no quantization, no algorithm/scenario modifications."""
from __future__ import annotations
import copy
import math
import pytest
import torch
from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay, compact_bytes
from scripts.gpu.v201_compact_replay_state import capture_compact_ring, restore_compact_ring
from scripts.gpu.v176_deferred_launch import parse_args, plan
from uav_network.algorithms.core.action_types import Action
from pathlib import Path


def _ring(*,device='cpu',fmt='fp32',envs=4,capacity=16):
    return CudaCompactReplay(capacity,(6,553),3318,envs=envs,final_capacity=16,
                             obs_storage_dtype=fmt,device=device)


def _step(ring,obs,next_obs,done=None):
    envs=ring.envs
    c=torch.zeros((envs,6,2),dtype=torch.float32,device=ring.device)
    dest=torch.zeros((envs,6),dtype=torch.int64,device=ring.device)
    rew=torch.arange(envs,dtype=torch.float32,device=ring.device)
    term=torch.zeros(envs,dtype=torch.float32,device=ring.device) if done is None else done
    ring.add_batch(obs,obs.reshape(envs,-1),Action(c,dest),rew,
                   next_obs,next_obs.reshape(envs,-1),term)


def _expected_sample_indices(ring,n):
    gen=torch.Generator(device=ring.device)
    gen.set_state(ring.rng.get_state())
    return torch.randint(len(ring),(n,),device=ring.device,generator=gen)


def _validate_pair(ring,n,full_obs,full_next):
    idx=_expected_sample_indices(ring,n)
    result=ring.sample(n)
    torch.testing.assert_close(result['observation'],full_obs[idx],rtol=0,atol=0,equal_nan=True)
    torch.testing.assert_close(result['next_observation'],full_next[idx],rtol=0,atol=0,equal_nan=True)
    assert result['observation'].dtype==torch.float32
    assert result['next_observation'].dtype==torch.float32
    assert result['state'].dtype==torch.float32
    assert torch.equal(result['observation'].reshape(n,-1),result['state'])


@pytest.mark.parametrize('device',['cpu']+(['cuda:0'] if torch.cuda.is_available() else []))
def test_fp32_exact_successor_terminal_and_negative_zero(device):
    torch.manual_seed(202)
    a=_ring(device=device)
    one=torch.randn((4,6,553),device=device,dtype=torch.float32)*0.001
    one[0,0,14]=1e-19
    one[2,3,20]=float('-0.0')
    two=torch.randn((4,6,553),device=device,dtype=torch.float32)*0.001
    next1=two.clone()
    # Reset/discontinuity on env1; must copy sparse next exactly.
    next1[1,4,14]=1e-23
    # +0/-0 compare numerically equal but NOT bit-identical, must store sparse.
    next1[2,3,20]=float('0.0');two[2,3,20]=float('-0.0')
    _step(a,one,next1)
    next2=torch.randn((4,6,553),device=device,dtype=torch.float32)*0.001
    _step(a,two,next2)
    expected_obs=torch.cat([one,two],dim=0)
    expected_next=torch.cat([next1,next2],dim=0)
    assert int(a._kind[1])==2
    assert int(a._kind[2])==2
    _validate_pair(a,8,expected_obs,expected_next)
    # Floating comparison misses signed-zero mismatch; verify bitwise metadata.
    assert a.data['observation'][2,3,20].view(torch.int32).item()==0x80000000-2**32
    assert a._sparse[a._sparse_ref[2],3,20].view(torch.int32).item()==0
    # Replay JSON-compatible checkpoint must preserve FP32 dtype and RNG.
    snap=capture_compact_ring(a)
    b=_ring(device=device)
    restore_compact_ring(b,snap)
    assert b.data['observation'].dtype==torch.float32
    assert torch.equal(b.rng.get_state().cpu(),a.rng.get_state().cpu())
    _validate_pair(b,8,expected_obs,expected_next)
    # Reject restoring FP32 into FP16 (no implicit precision downgrade).
    with pytest.raises(ValueError,match='dtype'):
        restore_compact_ring(_ring(device=device,fmt='fp16'),snap)


def test_fp32_preserves_tiny_values_and_fp16_does_not():
    a=_ring(fmt='fp32');b=_ring(fmt='fp16')
    obs=torch.zeros((4,6,553),dtype=torch.float32)
    obs[:,:,14]=1e-19;obs[:,:,15]=1e-5;obs[:,:,16]=1.000001
    n=obs.clone();n[:,:,14]=2e-19
    _step(a,obs,n);_step(b,obs,n)
    assert torch.equal(a.data['observation'][:4],obs)
    assert a.data['observation'][0,0,14].item()!=0
    assert b.data['observation'][0,0,14].item()==0
    assert not torch.equal(b.data['observation'][:4].float(),obs)


def test_memory_formula_fp32_real_allocation_cpu():
    a=_ring(fmt='fp32');b=_ring(fmt='fp16')
    assert a.allocated_bytes==compact_bytes(16,4,553,final_capacity=16,obs_storage_dtype='fp32')
    assert b.allocated_bytes==compact_bytes(16,4,553,final_capacity=16,obs_storage_dtype='fp16')
    assert a.allocated_bytes>b.allocated_bytes
    assert compact_bytes(1024000,1024,553,obs_storage_dtype='fp32')>compact_bytes(1024000,1024,553,obs_storage_dtype='fp16')
    with pytest.raises(ValueError,match='obs_storage_dtype'):
        compact_bytes(16,4,obs_storage_dtype='bf16')
    with pytest.raises(ValueError,match='obs_storage_dtype'):
        _ring(fmt='bf16')


@pytest.mark.parametrize('fmt',('cuda_compact_fp16','cuda_compact_fp32'))
def test_actual_fullflow_launcher_matd3_and_masac_allows_explicit_precision(fmt):
    for algorithm in ('matd3','masac'):
        for sharing in (False,True):
            flags=['--algorithm',algorithm,'--gpu-mode','dual','--v196-fast-t4-profile',
                   '--v196-batched-critics','--v200-flex-baseline',
                   '--v200-replay-capacity','524288','--v200-updates-per-step','2',
                   '--v200-snapshot-stride','500','--episodes','11000',
                   '--envs','512','--batch-size','2048','--replay-backend',fmt,
                   '--fp32-matmul-precision','highest']
            if sharing:flags+=['--parameter-sharing']
            else:flags+=['--v199-independent-bmm']
            args=parse_args(flags)
            x=plan(args,algorithm,Path('/tmp/v202_plan'), 'v202_test')
            cmd=x['training_command']
            assert cmd[cmd.index('--replay-backend')+1]==fmt
            assert cmd[cmd.index('--updates-per-step')+1]=='2'
            assert cmd[cmd.index('--envs')+1]=='512'
            assert cmd[cmd.index('--deferred-actor-every-vector-steps')+1]=='500'
            assert x['v196_storage_dtype']==('fp32_observation_fp32_training' if fmt.endswith('fp32') else 'fp16_observation_fp32_training')
            assert ('--share-actor-parameters' in cmd)==sharing
            assert ('--independent-bmm' in cmd)==(not sharing)


def test_memory_for_single_vs_dual_gpus_is_not_pooled():
    fp32_1m=compact_bytes(1024000,1024,553,obs_storage_dtype='fp32')
    fp16_1m=compact_bytes(1024000,1024,553,obs_storage_dtype='fp16')
    fp32_500k=compact_bytes(524288,512,553,obs_storage_dtype='fp32')
    # 2x16GiB means two separate allocations; cannot add them for learner GPU1.
    assert fp32_1m>12*(1024**3)
    assert fp32_1m+4*(1024**3)>16*(1024**3)
    assert fp16_1m+4*(1024**3)<16*(1024**3)
    assert fp32_500k+4*(1024**3)<12*(1024**3)


def test_budget_matrix_preserves_exposure_and_evaluation_snapshot_counts():
    from scripts.gpu.v202_budget_matrix import rows
    from scripts.gpu.v200_flexible_config import validate_budget
    for budget in (11000,20000):
        entries=rows(budget)
        assert len(entries)==4
        for z in entries:
            assert z['sample_exposure_per_transition']==8.0
            assert z['optimizer_updates_per_transition']==4/1024
            assert z['estimated_validation_episodes']==100*z['estimated_actor_candidates_if_all_horizon']
            assert z['replay_allocated_gib']>0
            validate_budget(envs=z['envs'],batch_size=z['batch'],updates_per_step=z['updates'],
                episodes=budget,replay_capacity=z['replay'],learning_starts=131072,
                snapshot_stride=z['snapshot_stride_vector_steps'])
        assert all(z['estimated_actor_candidates_if_all_horizon']==11 for z in entries) if budget==20000 else True
    a=rows(20000)
    assert next(z for z in a if z['system']=='Kaggle_T4x2_FP32')['replay_allocated_gib']>7.3
    assert next(z for z in a if z['system']=='Vast_RTX3060_12GiB_FP32')['replay_allocated_gib']<4.1
    assert not any('Kaggle_T4x2_FP32'==z['system'] and z['replay']>=1_000_000 for z in a)


def test_replay_budget_rejects_nominal_t4_one_million_full_fp32(monkeypatch):
    from types import SimpleNamespace
    from scripts.gpu.v196_profile_setup import replay_budget
    args=SimpleNamespace(fast_t4_profile=True,replay_backend='cuda_compact_fp32',
                         envs=1024,learner_device='cuda:1')
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(16*1024**3,16*1024**3))
    with pytest.raises(MemoryError,match='replay needs'):
        replay_budget(args,1024000,553)
    args.envs=512
    z=replay_budget(args,524288,553)
    assert z['backend']=='cuda_compact_fp32'
    assert z['storage_quantization']=='none_full_FP32'
    args.replay_backend='cuda_compact_fp16';args.envs=1024
    assert replay_budget(args,1024000,553)['backend']=='cuda_compact_fp16'


def test_fp32_ring_wrap_does_not_return_stale_pre_reset_next_state():
    a=_ring(fmt='fp32',envs=4,capacity=8)
    for i in range(10):
        obs=torch.full((4,6,553),float(i),dtype=torch.float32)
        nxt=torch.full_like(obs,float(i)+0.125)
        _step(a,obs,nxt)
    assert len(a)==8
    # Only latest two vectors (i=8 and 9) are live; old sparse refs recycled.
    for i in range(8):
        b=a.sample(8)
        assert all(float(v) in (8.,9.) for v in b['observation'][:,0,0])
        assert all(float(v) in (8.125,9.125) for v in b['next_observation'][:,0,0])


@pytest.mark.parametrize('mode',(
    'Kaggle_T4x2_FP32',
    'Kaggle_T4x2_FP16_storage_ablation',
    'Vast_RTX3060_12GiB_FP32',
    'Vast_RTX3090_4090_24GiB_FP32',
))
@pytest.mark.parametrize('episodes',(11000,20000))
def test_actual_four_way_pilot_launcher_plans_are_canonical(mode,episodes,tmp_path):
    from scripts.gpu.v202_four_way_pilot_plan import create_plans
    p=create_plans(mode,episodes,tmp_path)
    assert len(p['four_runs'])==4
    profile=p['profile']
    for case in p['four_runs']:
        cmd=case['real_training_command_without_execute']
        assert '--execute' not in cmd
        assert '--replay-action-mode' in cmd and cmd[cmd.index('--replay-action-mode')+1]=='raw'
        assert '--baseline-mode' in cmd and cmd[cmd.index('--baseline-mode')+1]=='canonical_continuous'
        assert cmd[cmd.index('--episode-steps')+1]=='1000'
        assert cmd[cmd.index('--learning-starts')+1]=='131072'
        assert cmd[cmd.index('--seed')+1]=='44'
        assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
        assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_'+profile['dtype']
        assert cmd[cmd.index('--batch-size')+1]==str(profile['batch'])
        assert cmd[cmd.index('--updates-per-step')+1]==str(profile['updates'])
        assert cmd[cmd.index('--envs')+1]==str(profile['envs'])
        assert cmd[cmd.index('--replay-capacity')+1]==str(profile['replay'])
        assert ('--share-actor-parameters' in cmd)==case['shared_actor']
        assert ('--independent-bmm' in cmd)==(not case['shared_actor'])
        assert '--amp-fp16' not in cmd and '--amp-bf16' not in cmd
        assert '--fused-adam' not in cmd
