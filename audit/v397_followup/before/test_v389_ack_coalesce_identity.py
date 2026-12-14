"""ACK coalescing preserves an existing frame, not a second admission."""
import warp as wp

from tests.test_v304_forwarding_ack_custody import _end_tx_v304, _set
from zhang_xue.gpu.kernels.mac_delivery_v383 import _deliver_data_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, PKT_E2E_ACK, ST_TX


@wp.kernel
def deliver_twice(s: NetworkBuffersV67, d: SimDimsV67):
    _deliver_data_v67(s, d, 0, d.gcs_id, 0, 0, 0, 123)
    _deliver_data_v67(s, d, 0, d.gcs_id, 0, 0, 0, 123)


def test_repeat_data_delivery_does_not_consume_a_second_ack_identity():
    n = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=2,
        device='cpu', routing_profile='dsdv', coalesce_queued_app_ack_v388=True)
    s = n.data
    start = int(s['next_pid'].numpy()[0])
    wp.launch(deliver_twice, 1, inputs=[n.state, n.dims], device='cpu')
    assert s['q_count'].numpy()[0, 2] == 1
    assert s['q_pid'].numpy()[0, 2, 0] == start
    assert s['next_pid'].numpy()[0] == start + 1
