"""V326 replacement for obsolete pre-V323 GPU-buffer assertion.

V307 expected one receiver interference scalar per radio, but original
UavNetSim's Channel can evaluate multiple overlapping PHY packets. V323
needs per-frame integration. Assert the new SoA shape and allocated bytes
instead of silently deselecting the legacy memory check without coverage.
"""
import math
import numpy as np
import pytest

from zhang_xue.gpu.layout_v67 import (
    make_shapes_v67, backing_bytes_per_environment_v67,
    assert_network_allocation_fits,
)
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import SOURCE_PHY_ACK_CAP


@pytest.mark.parametrize("num_uavs,q_cap,k_entries",[(2,8,1),(3,64,16),(6,200,62)])
def test_source_phy_ack_and_overlap_memory_are_accounted_exactly(num_uavs,q_cap,k_entries):
    n=num_uavs+1
    schema=make_shapes_v67(num_uavs=num_uavs,grid_w=20,q_cap=q_cap,k_entries=k_entries)
    assert schema["direct_ack_due"][0]==(SOURCE_PHY_ACK_CAP*n,)
    assert schema["direct_ack_end"][0]==(SOURCE_PHY_ACK_CAP*n,)
    assert schema["direct_ack_pid"][0]==(SOURCE_PHY_ACK_CAP*n,)
    assert schema["rx_interf_energy"][0]==(n+(1+SOURCE_PHY_ACK_CAP)*n*n,)
    assert schema["dsdv_purge_due"][0]==((4+SOURCE_PHY_ACK_CAP)*n,)
    assert schema["q_expiry"][0]==(n,4*q_cap)  # expiry, feed, channel and upstream TTL segments
    exact=sum(math.prod(shape)*np.dtype(dtype).itemsize for shape,dtype in schema.values())
    assert exact==backing_bytes_per_environment_v67(
        num_uavs=num_uavs,grid_w=20,q_cap=q_cap,k_entries=k_entries,
    )
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=num_uavs,grid_w=20,q_cap=q_cap,k_entries=k_entries,
        device="cpu",routing_profile="dsdv",source_multichannel=True,
    )
    for field in ("direct_ack_due","direct_ack_pid","rx_interf_energy","dsdv_purge_due","q_expiry"):
        assert net.data[field].shape==(1,*schema[field][0]),field
    assert net.active_soa_bytes_per_environment(
        num_uavs=num_uavs,grid_w=20,q_cap=q_cap,k_entries=k_entries,
    )==exact


def test_gpu_source_layout_preflight_fails_closed_without_guessing_memory():
    expected=backing_bytes_per_environment_v67(6,20,q_cap=200,k_entries=62)
    # Check arithmetic against explicit safe allocation bound, no CUDA needed.
    with pytest.raises(MemoryError,match="Network SoA"):
        assert_network_allocation_fits(
            1024,6,20,q_cap=200,k_entries=62,
            free_bytes=expected*1024,reserve_bytes=0,safety_fraction=.85,
        )
    info=assert_network_allocation_fits(
        1024,6,20,q_cap=200,k_entries=62,
        free_bytes=expected*1024*2,reserve_bytes=0,safety_fraction=.85,
    )
    assert info["estimated_network_bytes"]==expected*1024
