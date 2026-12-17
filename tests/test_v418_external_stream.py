"""Public Torch/Warp interop must publish writes to the restored Warp stream."""
from types import SimpleNamespace
import pytest
import torch
import warp as wp
from baselines_clean.warp_torch_stream_scope_v414 import adapter_stream_scope_v414
from baselines_clean.runtime_guards_v421 import adapter_stream_scope_v421

@wp.kernel
def read_shared(src:wp.array(dtype=wp.float32),dst:wp.array(dtype=wp.float32)):
    dst[0]=src[0]

@pytest.mark.parametrize('scope',[adapter_stream_scope_v414,adapter_stream_scope_v421])
def test_scope_publishes_to_external_warp_consumer(scope):
    if not torch.cuda.is_available():
        pytest.skip('requires Vast CUDA')
    wp.init();device=torch.device('cuda:0')
    original=torch.cuda.current_stream(device)
    adapter=SimpleNamespace(device=device,wp=wp,_wp_stream=wp.stream_from_torch(original),
        _warp_scope_depth=0,_cached_torch_stream_ptr=int(original.cuda_stream))
    restored=wp.get_stream(str(device))
    x=torch.zeros(1,device=device);xw=wp.from_torch(x);out=wp.zeros(1,device=str(device))
    wp.launch(read_shared,1,inputs=[xw,out],device=str(device),stream=restored)
    wp.synchronize_device(str(device))
    producer=torch.cuda.Stream(device=device)
    for _ in range(3):
        x.zero_();torch.cuda.synchronize(device)
        with torch.cuda.stream(producer):
            with scope(adapter):
                torch.cuda._sleep(100000000)
                x.fill_(7.)
        wp.launch(read_shared,1,inputs=[xw,out],device=str(device),stream=restored)
        wp.synchronize_stream(restored)
        actual=float(out.numpy()[0])
        producer.synchronize()
        assert actual==7.,'Restored Warp stream read a stale shared tensor'
