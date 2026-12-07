"""CUDA executable preflight for Warp 1.18 <-> PyTorch pointer-sharing on target GPU."""
from __future__ import annotations
import json,sys
import torch
import warp as wp

@wp.kernel
def _inc_one(x: wp.array(dtype=wp.float32)):
    i=wp.tid()
    x[i]=x[i]+1.0

def main():
    if not torch.cuda.is_available() or not wp.is_cuda_available():
        raise RuntimeError("CUDA GPU unavailable to either PyTorch or Warp")
    t=torch.arange(2048,dtype=torch.float32,device="cuda:0")
    w=wp.from_torch(t)
    v=wp.to_torch(w)
    torch_ptr=t.data_ptr()
    warp_ptr=int(w.ptr)
    view_ptr=v.data_ptr()
    assert warp_ptr==torch_ptr==view_ptr,(warp_ptr,torch_ptr,view_ptr)
    wp.launch(_inc_one,dim=t.numel(),inputs=[w],device="cuda:0")
    torch.cuda.synchronize()
    torch_expected=torch.arange(2048,dtype=torch.float32,device="cuda:0")+1
    assert torch.equal(t,torch_expected), "Warp CUDA did not mutate Torch shared memory"
    # Read-after-write on both APIs, WITHOUT host copy or .numpy() roundtrip.
    t.add_(2)
    assert torch.equal(wp.to_torch(w),torch_expected+2)
    print(json.dumps({"preflight":"PASS","warp_version":wp.__version__,
       "torch_version":torch.__version__,"torch_cuda":torch.version.cuda,
       "cuda_name":torch.cuda.get_device_name(0),"shape":2048,
       "same_pointer":True,"warp_torch_bidirectional_write":True}))
if __name__=="__main__":main()
