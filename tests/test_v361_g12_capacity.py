"""G12 CPU-only proof gates: exact FP32 payload and explicit missing CUDA.

A PASS here is a valid *partial* G12 result, NOT LOCKED_GPU or full-ready.
"""
from __future__ import annotations
import pytest
from scripts.audit.g12_cpu_capacity_v361 import (
    payload_per_transition_bytes,replay_payload,pilot_replay_hard_limit,hardware_probe,
)


def test_exact_float32_replay_payload_math_independent_of_allocator():
    # 2 observations @6x95 + 6x4 continuous + 6x8 one-hot + two scalars.
    expected=4*((2*6*95)+(6*4)+(6*8)+2)
    assert expected==4856
    assert payload_per_transition_bytes()==expected
    for capacity in (2048,4096,500_000,1_000_000):
        got=replay_payload(capacity)
        assert got['minimum_fp32_payload_bytes']==capacity*4856
    assert replay_payload(500_000)['minimum_fp32_payload_bytes']==2_428_000_000
    assert replay_payload(1_000_000)['minimum_fp32_payload_bytes']==4_856_000_000


def test_short_cpu_runner_retains_only_4096_not_500k_transition():
    # This is an objective product gap for long training, not a successful
    # acceptance of the user's 500k replay requirement.
    assert pilot_replay_hard_limit()==4096
    assert pilot_replay_hard_limit()<500_000


def test_g12_must_not_be_marked_gpu_verified_without_cuda_driver():
    # If a future Sandbox has GPU, skip (actual GPU parity is a separate test).
    h=hardware_probe()
    if h['torch_cuda_available'] and h['warp_cuda_available']:
        pytest.skip('CUDA present; run actual GPU-vs-CPU parity tests, not CPU blocker')
    assert h['cuda_device_count']==0
    import json
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1]
    manifest=json.loads((repo/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    g=next(g for g in manifest['gates'] if g['id']=='G12')
    assert g['status']!='LOCKED_CPU', 'G12 must not be sealed without GPU verification'


def test_a_forged_candidate_g12_cannot_be_closed_with_cpu_only_test():
    # Even valid SHAs and a real local pytest file must not be enough to seal
    # the mandatory GPU/long-run gate through V353's generic CPU closer.
    import copy,hashlib,json
    from pathlib import Path
    from scripts.audit.close_gate_v353 import validate_request
    root=Path(__file__).resolve().parents[1]
    manifest=json.loads((root/'docs/V349_INCREMENTAL_AUDIT/gates.json').read_text())
    data=copy.deepcopy(manifest)
    # Test the GPU-specific prohibition independently of gates temporarily
    # REOPENED for a newer production release. Those gates must still pass
    # their own SHA+full-flow reclosure before any real future G12 attempt.
    for prior in data['gates'][:11]:
        prior['status']='LOCKED_CPU'
    g=next(g for g in data['gates'] if g['id']=='G12')
    g['status']='CANDIDATE_CPU'
    rel='scripts/audit/g12_cpu_capacity_v361.py'
    g['locked_sha256']={rel:hashlib.sha256((root/rel).read_bytes()).hexdigest()}
    g['closure_test']='tests/test_v361_g12_capacity.py'
    with pytest.raises(ValueError,match='G12_GPU_REQUIRED'):
        validate_request(data,'G12')
