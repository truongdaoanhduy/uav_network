"""V203 dedicated Kaggle 2×T4 E1024/B4096/U4 strict-FP32 plans.

These tests do not claim a full Kaggle training run or improved RL returns.
"""
from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import hashlib
import pytest
import torch
from scripts.gpu.v203_kaggle_fp32_e1024_b4096_u4 import build
from scripts.gpu.v200_flexible_config import validate_budget
from scripts.gpu.v196_cuda_compact_replay import compact_bytes
from scripts.gpu.v196_profile_setup import replay_budget


@pytest.mark.parametrize('episodes,stride',[(11000,1000),(20000,2000)])
@pytest.mark.parametrize('capacity',(524288,655360))
def test_four_baselines_same_budget_and_fp32_loss_untouched(episodes,stride,capacity,tmp_path):
    p=build(episodes,tmp_path,replay_capacity=capacity)
    assert len(p['runs'])==4
    assert (p['envs'],p['batch_size'],p['updates_per_vector_step'],p['replay_capacity'])==(1024,4096,4,capacity)
    assert p['samples_per_collected_transition']==16
    assert p['optimizer_updates_per_collected_transition']==4/1024
    assert p['validation_actor_stride']==stride
    assert p['replay_GiB']==compact_bytes(capacity,1024,obs_storage_dtype='fp32')/2**30
    assert p['storage_dtype']=='FP32'
    assert p['world_device']=='cuda:0' and p['learner_device']=='cuda:1'
    assert p['learning_starts_transitions']==131072
    seen=set()
    for entry in p['runs']:
        seen.add(entry['label'])
        cmd=entry['worker_command_from_actual_parser']
        assert entry['execute'] is False
        assert '--execute' not in cmd
        assert cmd[cmd.index('--batch-size')+1]=='4096'
        assert cmd[cmd.index('--envs')+1]=='1024'
        assert cmd[cmd.index('--updates-per-step')+1]=='4'
        assert cmd[cmd.index('--replay-capacity')+1]==str(capacity)
        assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
        assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
        assert cmd[cmd.index('--baseline-mode')+1]=='canonical_continuous'
        assert cmd[cmd.index('--replay-action-mode')+1]=='raw'
        assert cmd[cmd.index('--episode-steps')+1]=='1000'
        assert cmd[cmd.index('--lr-schedule')+1]=='constant'
        assert cmd[cmd.index('--deferred-actor-every-vector-steps')+1]==str(stride)
        assert '--amp-fp16' not in cmd and '--amp-bf16' not in cmd
        assert '--fused-adam' not in cmd
        assert ('--share-actor-parameters' in cmd)==entry['label'].endswith('_shared')
        assert ('--independent-bmm' in cmd)==entry['label'].endswith('_independent')
    assert seen=={'matd3_shared','matd3_independent','masac_shared','masac_independent'}


def test_r1m_fp32_t4_rejected_at_plan_but_r655360_optional(tmp_path):
    with pytest.raises(ValueError,match='R1M is too large'):
        build(11000,tmp_path,replay_capacity=1024000)
    for r in (524288,655360):
        z=validate_budget(envs=1024,batch_size=4096,updates_per_step=4,
                          episodes=11000,replay_capacity=r,learning_starts=131072,
                          snapshot_stride=1000)
        assert z['samples_per_transition']==16
        assert z['replay_vector_steps']==r//1024
    assert compact_bytes(1024000,1024,obs_storage_dtype='fp32')/2**30 > 13.5


def test_t4_fp32_1m_rejected_by_live_preflight_reserve(monkeypatch):
    args=SimpleNamespace(fast_t4_profile=True,envs=1024,learner_device='cuda:1',
                         replay_backend='cuda_compact_fp32')
    free=15*2**30  # approximately card usable free bytes; no other jobs
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda dev:(free,free))
    for r in (524288,655360):
        result=replay_budget(args,r,553)
        assert result['backend']=='cuda_compact_fp32'
        assert result['allocated_bytes']+result['reserved_bytes']<free
        assert result['storage_quantization']=='none_full_FP32'
    with pytest.raises(MemoryError,match='replay needs'):
        replay_budget(args,1024000,553)


def test_core_algorithm_scenario_sha_untouched():
    root=Path(__file__).resolve().parents[1]
    frozen={'uav_network/algorithms/baselines/canonical_continuous.py':
            'b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135',
            'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml':
            '8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'}
    for file,expected in frozen.items():
        assert hashlib.sha256((root/file).read_bytes()).hexdigest()==expected
