"""V326 semantic replacement for pre-V305 brittle V160 pending gate.

The historical V160 test searched for a literal variable name p_idx
in the Warp kernel. Current per-destination W1/W2/W4 implementation
uses idx and live expiration arithmetic. Check actual kernel behavior.
"""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.inject_v67 import inject_v67,compute_dirty_dest_v67


@pytest.mark.parametrize("device", ["cpu","cuda:0"])
def test_live_e2e_pending_blocks_only_own_destination_and_expiry_releases(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("GPU check deferred until CUDA is available")
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=2,grid_w=2,q_cap=8,k_entries=1,
        enable_data_mule=False,window_per_destination=1,
        device=device,routing_profile="dsdv",source_multichannel=True,
    )
    s=net.data
    wp.to_torch(s["now"])[0]=1_000_000
    wp.to_torch(s["ledger_gen"])[0,0,0,1]=7
    wp.to_torch(s["ledger_pos"])[0,0,0,1]=256

    def check():
        wp.launch(compute_dirty_dest_v67,dim=(1,2,3),inputs=[net.state,net.dims],device=device)
        return s["dirty_dest"].numpy().copy()
    before=check()
    assert int(before[0,0,2])==1
    assert int(before[0,0,1])==1

    dest=wp.array(np.array([[2,-1]],np.int32),device=device,dtype=wp.int32)
    wp.launch(inject_v67,dim=(1,2),inputs=[net.state,net.dims,dest],device=device)
    assert int(s["pending_valid"].numpy()[0,0,1])==1
    active=check()
    assert int(active[0,0,2])==0  # live W=1 GCS pending blocks GCS
    assert int(active[0,0,1])==1  # unrelated peer destination NOT blocked

    expire_at=int(s["pending_expiry"].numpy()[0,0,1])
    wp.to_torch(s["now"])[0]=expire_at
    released=check()
    assert int(released[0,0,2])==1
    assert int(released[0,0,1])==1
