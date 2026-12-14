"""Order adapter operations across actual Torch streams without a host wait."""
from contextlib import contextmanager
import torch


@contextmanager
def adapter_stream_scope_v414(adapter):
    if adapter._wp_stream is None:
        yield
        return
    current = torch.cuda.current_stream(adapter.device)
    pointer = int(current.cuda_stream)
    if adapter._warp_scope_depth:
        if pointer != adapter._cached_torch_stream_ptr:
            raise RuntimeError('Torch CUDA stream changed inside nested Warp scope')
        adapter._warp_scope_depth += 1
        try:
            yield
        finally:
            adapter._warp_scope_depth -= 1
        return
    switched = pointer != adapter._cached_torch_stream_ptr
    previous = getattr(adapter, '_previous_torch_stream_v414', None)
    if switched:
        # ScopedStream's implicit entry wait refers to Warp's restored global
        # stream. It cannot identify the previous Torch stream used by us.
        if previous is not None:
            current.wait_stream(previous)
        adapter._cached_torch_stream_ptr = pointer
        adapter._wp_stream = adapter.wp.stream_from_torch(current)
    adapter._warp_scope_depth = 1
    try:
        with adapter.wp.ScopedStream(adapter._wp_stream,
                                     sync_enter=switched, sync_exit=False):
            yield
    finally:
        adapter._previous_torch_stream_v414 = current
        adapter._warp_scope_depth = 0
