import pytest,torch
from audit.track3.t4_fp32_memory_preflight_v395 import estimate_track3_fp32,require_free_vram

def test_memory_q200_and_replay_are_exact_and_no_gpu_allocation():
    d=estimate_track3_fp32()
    assert d['allocatable_transitions']==1_000_448
    assert d['sampleable_transitions_when_full']==1_000_448
    assert d['batch_size']==2048
    assert 2.18<d['replay']['total_bytes']/1024**3<2.20
    # V420 includes GCS attempt counters (7x7), and all current layout fields.
    # Verify actual one-environment backing allocations, not the stale V395 range.
    import numpy as np
    from zhang_xue.gpu.layout_v67 import make_shapes_v67
    shapes=make_shapes_v67(num_uavs=6,grid_w=20,q_cap=200)
    assert shapes['source_attempt_key'][0]==(7,7,512)
    allocated=sum(np.empty(shape,dtype=dtype).nbytes for shape,dtype in shapes.values())
    assert allocated==1_546_601
    assert d['radio_soa_bytes']==1024*allocated
    assert d['known_tensors_bytes']==d['replay']['total_bytes']+d['radio_soa_bytes']
    assert not d['can_claim_gpu_fit'] and not d['has_cuda_measurement']

def test_memory_fail_closed_invalid_shape_or_unavailable_gpu():
    with pytest.raises(ValueError):estimate_track3_fp32(envs=1024,boundary_cap=100)
    with pytest.raises(TypeError):estimate_track3_fp32(T=977.5)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError,match='CUDA'):
            require_free_vram(estimate_track3_fp32(),'cuda:0')
