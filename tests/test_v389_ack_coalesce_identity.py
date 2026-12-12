"""ACK coalescing preserves an existing frame, not a second admission."""
import pytest
import warp as wp

from tests.test_v304_forwarding_ack_custody import _set
from zhang_xue.gpu.kernels.mac_delivery_v383 import _deliver_data_v67
from zhang_xue.gpu.kernels.mac_v67 import _start_v67
from zhang_xue.gpu.kernels.event_finish_v383 import _finish_tx_v67
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v319
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, PKT_E2E_ACK, ST_IDLE, E2E_ACK_FRAME_US,
)


@wp.kernel
def deliver_twice(s: NetworkBuffersV67, d: SimDimsV67):
    _deliver_data_v67(s, d, 0, d.gcs_id, 0, 0, 0, 123)
    _deliver_data_v67(s, d, 0, d.gcs_id, 0, 0, 0, 123)


@wp.kernel
def finish_relay_frame(s: NetworkBuffersV67, d: SimDimsV67, integrate_rf: int):
    # The source-compatible PHY requires gain-weighted exposure over the frame.
    # A decode-time rx_sig fixture alone intentionally cannot create reception.
    _start_v67(s, d, 0, 0, E2E_ACK_FRAME_US, 1, 0, 17,
               0.1, 1.0e-9, 1.0e-12, 3.9810717, wp.uint32(0))
    s.now[0] = E2E_ACK_FRAME_US
    if integrate_rf != 0:
        _source_overlap_energy_v319(s, d, 0, s.now[0], 0.1)
    _finish_tx_v67(s, d, 0, 0, 1.0e-12, 3.9810717)


def test_repeat_data_delivery_does_not_consume_a_second_ack_identity():
    n = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=2,
        device='cpu', routing_profile='dsdv', coalesce_queued_app_ack_v388=True)
    s = n.data
    start = int(s['next_pid'].numpy()[0])
    wp.launch(deliver_twice, 1, inputs=[n.state, n.dims], device='cpu')
    assert s['q_count'].numpy()[0, 2] == 1
    assert s['q_pid'].numpy()[0, 2, 0] == start
    assert s['next_pid'].numpy()[0] == start + 1


@pytest.mark.parametrize("integrate_rf", [False, True])
def test_relay_coalescing_preserves_original_metadata_and_still_hop_acks(integrate_rf):
    n = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=2,
        device='cpu', routing_profile='dsdv', coalesce_queued_app_ack_v388=True)
    s = n.data
    for key, index, value in (
        ('now', (0,), 0), ('state', (0, 0), ST_IDLE), ('active_slot', (0, 0), 0),
        ('next_hop', (0, 0), 1), ('rx_lock', (0, 1), 0),
        ('rx_sig', (0, 1), 10.), ('gain', (0, 0, 1), 1.),
        ('next_pid', (0,), 100), ('q_visited', (0, 0, 0), 1),
        ('q_expiry', (0, 0, 0), 10_000_000), ('q_expiry', (0, 0, 4), 11),
        ('q_expiry', (0, 1, 0), 9_000_000), ('q_expiry', (0, 1, 4), 6),
    ):
        _set(s, key, index, value)
    for radio, pid in ((0, 17), (1, 23)):
        _set(s, 'q_count', (0, radio), 1)
        for key, val in (('q_used', 1), ('q_order', 0), ('q_pid', pid),
            ('q_src', 0), ('q_dst', 2), ('q_type', PKT_E2E_ACK), ('q_seq', 123)):
            _set(s, key, (0, radio, 0), val)
    wp.launch(finish_relay_frame, 1, inputs=[n.state, n.dims, int(integrate_rf)], device='cpu')
    assert s['q_count'].numpy()[0, 1] == 1
    assert bool(17 in s['direct_ack_pid'].numpy()[0]) == integrate_rf
    exposure = s['rx_rf_exposure_v383'].numpy()[0, int(n.dims.n_radio) + 1]
    assert float(exposure) == pytest.approx(.1 * E2E_ACK_FRAME_US if integrate_rf else 0.)
    assert s['q_pid'].numpy()[0, 1, 0] == 23
    assert s['q_expiry'].numpy()[0, 1, 0] == 9_000_000
    assert s['q_expiry'].numpy()[0, 1, 4] == 6
    assert s['next_pid'].numpy()[0] == 100
