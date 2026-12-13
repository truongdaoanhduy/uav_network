"""V409 D5-15/16: replay boundary telemetry keeps integer precision and exact FP32 ratio."""
import struct
import pytest
import torch
from baselines_clean.gpu_ring_replay_1m_fp32 import GpuRingReplayFP32

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_d5_16_telemetry_large_counter_int64_exact_and_one_fp32_ratio(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip("CUDA requires Vast")
    r=GpuRingReplayFP32(num_envs=2,time_capacity=3,num_agents=2,obs_dim=5,
        cont_dim=4,disc_dim=8,boundary_capacity=16,resample_passes=0,device=device)
    v=2**32+123
    r._boundary_ptr.fill_(v)
    r.boundary_overflow_count.fill_(2**25+5)
    r.last_valid_sample_ratio.fill_(0.375)
    r._stat_samples_drawn.fill_(2**35+7)
    r._stat_pre_resample_overwritten.fill_(2**24+3)
    r._stat_post_resample_invalid.fill_(2**25+6)
    result=r.boundary_telemetry()
    assert result["boundary_ptr"]==float(v)
    assert result["boundary_overflow_count"]==float(2**25+5)
    assert result["last_valid_sample_ratio"]==pytest.approx(0.375,abs=0)
    assert result["samples_drawn"]==float(2**35+7)
    assert result["pre_resample_overwritten_rate"]==pytest.approx((2**24+3)/(2**35+7))
    assert result["post_resample_invalid_rate"]==pytest.approx((2**25+6)/(2**35+7))

def test_d5_15_source_governance_replay_and_world_not_over_500():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    for relative in ('baselines_clean/gpu_ring_replay_1m_fp32.py',
                     'research/zhang_xue/src/zhang_xue/gpu/mission_v79.py',
                     'scripts/gpu/one_hop_world_v365.py'):
        assert len((root/relative).read_text().splitlines())<=500,relative
