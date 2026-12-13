"""V327 physical ACK capacity guard: 6 UAVs, 1 GCS, source PHY ACK windows.

Each source node has a single DATA MAC transmitter. Data packet frames
cannot end twice within SIFS+ACK airtime for the same source. For R radios
there are <=R-1 possible distinct DATA senders toward one receiver.
The fixed 8 PHY ACK sidecars are sufficient for R=7 (6 UAV + GCS),
but not for arbitrary user-configured R=31. Fail *before* allocation.
"""
import pytest
import warp as wp
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67
from zhang_xue.gpu.kernels.events_v67 import _v324_enqueue_source_phy_ack
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    SOURCE_PHY_ACK_CAP, TX_MAC_ACK_US, SIFS_US, UPSTREAM_DATA_HEADER_US,
)


def test_ack8_mathematically_sufficient_for_six_uavs():
    assert SOURCE_PHY_ACK_CAP==8
    n_uav=6
    n_radio=n_uav+1
    assert n_radio-1<=SOURCE_PHY_ACK_CAP
    assert SIFS_US+TX_MAC_ACK_US==130
    assert UPSTREAM_DATA_HEADER_US>=130
    # For source 2Mbps, shortest generic DATA frame exceeds ACK lifetime.
    # Therefore each of <=6 transmitting neighbors can create <=1 live ACK.
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=6,grid_w=2,q_cap=8,
        routing_profile="dsdv",source_multichannel=True,device="cpu",
    )
    assert net.dims.n_radio==7


@pytest.mark.parametrize("num_uavs",[9,12,30])
def test_no_silent_unproven_phy_ack_capacity_on_larger_topologies(num_uavs):
    with pytest.raises(ValueError,match="source PHY ACK"):
        WarpCompressedRadioNetworkV67(
            1,num_uavs=num_uavs,grid_w=2,q_cap=8,
            routing_profile="dsdv",source_multichannel=True,device="cpu",
        )


@wp.kernel
def _six_simultaneous_source_phy_acks(s:NetworkBuffersV67,d:SimDimsV67,slots:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=10_000
    for sender in range(1,7):
        slots[sender-1]=_v324_enqueue_source_phy_ack(s.direct_ack_dst,s.direct_ack_due,s.direct_ack_end,s.direct_ack_pid,s.dsdv_purge_due,s.now,s.overflow,d,e,0,sender,1000+sender,1)


def test_six_uavs_six_overlapping_hop_acks_admitted_without_overflow():
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=6,grid_w=2,q_cap=8,
        routing_profile="dsdv",source_multichannel=True,device="cpu",
    )
    slots=wp.zeros((6,),dtype=wp.int32,device="cpu")
    wp.launch(_six_simultaneous_source_phy_acks,dim=1,inputs=[net.state,net.dims,slots],device="cpu")
    assert slots.numpy().tolist()==list(range(6))
    assert int(net.data["overflow"].numpy()[0])==0
    for k in range(6):
        idx=k*net.dims.n_radio
        assert int(net.data["direct_ack_dst"].numpy()[0,idx])==k+1
        assert int(net.data["direct_ack_pid"].numpy()[0,idx])==1001+k
        assert int(net.data["direct_ack_due"].numpy()[0,idx])==10_010
