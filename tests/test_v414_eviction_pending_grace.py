"""A DATA eviction after a real attempt retains at most 500ms pending grace."""
import warp as wp
import pytest
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from tests.test_v391_z3_c04_evicted_pdr_censor import _evict_with_ack


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_full_queue_ack_eviction_caps_attempted_data_pending_grace(device):
    if device.startswith('cuda') and not wp.is_cuda_available():pytest.skip('CUDA required')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=2,
        device=device,routing_profile="neighbor82",neighbor82_v377=True,
        enable_peer_telemetry=True,pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit=1
    wp.launch(_evict_with_ack,1,[net.state,net.dims,0,1,0],device=device)
    assert int(net.data["pending_valid"].numpy()[0,0,0])==2  # bounded ACK grace
    now=int(net.data["now"].numpy()[0])
    assert int(net.data["pending_expiry"].numpy()[0,0,0])==now+500_000
    assert int(net.data["pdr_gcs_offered"].numpy()[0])==2
