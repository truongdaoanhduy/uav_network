"""Warp preflight can reclaim unused Torch cache before rejecting an allocation."""
import pytest
import torch
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_tiny_warp_world_after_large_torch_cache_is_reclaimable():
    torch.cuda.empty_cache()
    free,_=torch.cuda.mem_get_info()
    if free<10_000_000_000:pytest.skip('Requires an otherwise idle 12GB GPU')
    unused=torch.empty(2_300_000_000,dtype=torch.float32,device='cuda:0')
    del unused
    assert torch.cuda.memory_reserved()>9_000_000_000
    assert torch.cuda.memory_allocated()<100_000_000
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cuda:0',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    net.reset()
    assert int(net.data['overflow'].numpy()[0])==0

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_tiny_world_after_unused_warp_pool_is_reclaimable():
    wp.init();dev=wp.get_device('cuda:0')
    if not wp.is_mempool_enabled(dev):pytest.skip('Requires Warp mempool')
    old=wp.get_mempool_release_threshold(dev)
    try:
        torch.cuda.empty_cache()
        wp.set_mempool_release_threshold(dev,32*1024**3)
        unused=wp.empty((1_150_000_000,8),dtype=wp.uint8,device=dev)
        wp.synchronize_device(dev)
        del unused
        wp.synchronize_device(dev)
        assert wp.get_mempool_used_mem_current(dev)<100_000_000
        net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cuda:0',
            routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
        net.reset()
        assert int(net.data['overflow'].numpy()[0])==0
    finally:
        wp.set_mempool_release_threshold(dev,old)
        wp.synchronize_device(dev)
