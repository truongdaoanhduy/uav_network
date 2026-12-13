"""V302 source-derived DATA airtime profile; legacy behavior unchanged.

Source: UavNetSim pinned utils/config.py IP 160b, MAC 112b, PHY 192b;
phy/channel.py packet_length / BIT_RATE * 1e6, BIT_RATE=2e6.
Custom DS entry=8B; no claim of upstream 1024B traffic parity.
"""
import pytest
import warp as wp

from zhang_xue.gpu.kernels.events_v67 import _frame_airtime_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_TX, UPSTREAM_DATA_HEADER_US
from zhang_xue.gpu.mission_v79 import GPUWorldV79Params


@wp.kernel
def _tx_duration(s: NetworkBuffersV67, dims: SimDimsV67, output: wp.array(dtype=wp.int32)):
    output[0] = _frame_airtime_v67(s.active_slot,s.q_entries,s.q_type,s.state, dims, 0, 0)


@pytest.mark.parametrize('profile,header', [
    ('v300_legacy',280), ('uavnetsim_header',232)
])
def test_real_warp_cpu_frame_duration(profile,header):
    net=WarpCompressedRadioNetworkV67(
        1, num_uavs=2, grid_w=2, q_cap=2, device='cpu',
        data_frame_profile=profile,
    )
    s=net.data
    assert int(net.dims.data_header_us)==header
    wp.to_torch(s['state'])[0,0]=ST_TX
    wp.to_torch(s['active_slot'])[0,0]=0
    wp.to_torch(s['q_type'])[0,0,0]=0
    wp.to_torch(s['q_entries'])[0,0,0]=10
    result=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(_tx_duration,dim=1,inputs=[net.state,net.dims,result],device='cpu')
    assert int(result.numpy()[0])==header+32*10


def test_profile_rejects_unknown_and_upstream_bits_are_explicit():
    assert UPSTREAM_DATA_HEADER_US==(160+112+192)//2==232
    with pytest.raises(ValueError, match='data_frame_profile'):
        WarpCompressedRadioNetworkV67(1,device='cpu',data_frame_profile='no_overhead')
    with pytest.raises(ValueError, match='data_frame_profile'):
        GPUWorldV79Params(data_frame_profile='no_overhead').validate()
    assert GPUWorldV79Params().data_frame_profile=='v300_legacy'
