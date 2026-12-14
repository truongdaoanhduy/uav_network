"""Reclaim inactive allocator caches once before rejecting a Warp allocation."""
from .layout_v67 import assert_network_allocation_fits
from .state_v67 import wp


def check_cuda_network_memory_v414(device,num_envs,num_uavs,grid_w,**kwargs):
    def check():
        return assert_network_allocation_fits(num_envs,num_uavs,grid_w,
            free_bytes=int(device.free_memory),**kwargs)
    try:
        return check()
    except MemoryError:
        # Construction-time fallback only. Collect unreachable worlds, then
        # release unused allocator blocks; live arrays/tensors remain allocated.
        import gc
        gc.collect()
        try:
            import torch
        except ImportError:
            torch=None
        if torch is not None and torch.cuda.is_available():
            with torch.cuda.device(device.ordinal):
                torch.cuda.empty_cache()
        if wp.is_mempool_enabled(device):
            threshold=wp.get_mempool_release_threshold(device)
            try:
                wp.set_mempool_release_threshold(device,0)
                wp.synchronize_device(device)
            finally:
                wp.set_mempool_release_threshold(device,threshold)
        return check()
