"""V324 original UavNetSim can schedule multiple independent PHY ACKs.

Test GPU's bounded equivalent has lossless admission up to cap and fails
closed on cap+1, preserving every previously admitted packet/channel.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, SOURCE_PHY_ACK_CAP, NEVER_US,
)
from zhang_xue.gpu.kernels.events_v67 import _v324_enqueue_source_phy_ack


@wp.kernel
def _fill_direct_ack_cap(
    s: NetworkBuffersV67, dims: SimDimsV67, allocations: wp.array2d(dtype=wp.int32),
):
    e=wp.tid()
    s.now[e]=123
    for k in range(SOURCE_PHY_ACK_CAP+1):
        ch=1 if k%3==0 else (6 if k%3==1 else 11)
        allocations[e,k]=_v324_enqueue_source_phy_ack(
            s.direct_ack_dst,s.direct_ack_due,s.direct_ack_end,s.direct_ack_pid,s.dsdv_purge_due,s.now,s.overflow,dims,e,1,0,1000+100*e+k,ch,
        )


@pytest.mark.parametrize("device", ["cpu","cuda:0"])
@pytest.mark.parametrize("source_multichannel", [False,True])
def test_direct_ack_cap_fail_closed_no_silent_packet_loss(device,source_multichannel):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("GPU will be tested when available")
    envs=4
    net=WarpCompressedRadioNetworkV67(
        envs, num_uavs=3, grid_w=2, q_cap=8, device=device,
        routing_profile="dsdv", source_multichannel=source_multichannel,
    )
    s=net.state
    slots=wp.zeros((envs,SOURCE_PHY_ACK_CAP+1),dtype=wp.int32,device=device)
    wp.launch(_fill_direct_ack_cap,dim=envs,inputs=[s,net.dims,slots],device=device)
    a=slots.numpy()
    bound=SOURCE_PHY_ACK_CAP  # capacity is independent of channel count
    np.testing.assert_array_equal(a[:,:bound],np.arange(bound,dtype=np.int32)[None,:].repeat(envs,axis=0))
    np.testing.assert_array_equal(a[:,bound:],-1)
    assert set(net.data["overflow"].numpy().tolist())=={4}
    for e in range(envs):
        for k in range(bound):
            idx=1+k*net.dims.n_radio
            assert int(net.data["direct_ack_due"].numpy()[e,idx])==123+net.dims.sifs_us
            assert int(net.data["direct_ack_end"].numpy()[e,idx])==NEVER_US
            assert int(net.data["direct_ack_dst"].numpy()[e,idx])==0
            assert int(net.data["direct_ack_pid"].numpy()[e,idx])==1000+100*e+k
            ch_index=1+(3 if k==0 else 4+k)*net.dims.n_radio
            assert int(net.data["dsdv_purge_due"].numpy()[e,ch_index])==[1,6,11][k%3]
        for k in range(bound,SOURCE_PHY_ACK_CAP):
            idx=1+k*net.dims.n_radio
            assert int(net.data["direct_ack_due"].numpy()[e,idx])==NEVER_US
            assert int(net.data["direct_ack_pid"].numpy()[e,idx])==-1
