"""V302 deterministic Warp CPU queue-admission regression.

Based on pinned UavNetSim routing/greedy/greedy.py:153-179 and
routing/dsdv/dsdv.py:210-237: relay queue full -> no per-hop ACK.
Not a claim of IEEE 802.11 MAC-layer standard equivalence.
"""
import pytest
import warp as wp

from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_SIFS, ST_TX, ST_WAIT_ACK


@wp.kernel
def _end_tx(s: NetworkBuffersV67, d: SimDimsV67):
    _finish_tx_v67(s, d, 0, 0, 1.0e-12, 3.9810717)


def _set(s, name, index, value):
    wp.to_torch(s[name])[index] = value


def _fixture(qcap):
    net = WarpCompressedRadioNetworkV67(
        num_envs=1, num_uavs=2, grid_w=2, q_cap=qcap, device="cpu"
    )
    s=net.data
    _set(s, "now", (0,), 1000)
    _set(s, "state", (0,0), ST_TX)
    _set(s, "state", (0,1), 0)
    _set(s, "active_slot", (0,0), 0)
    _set(s, "next_hop", (0,0), 1)
    _set(s, "tx_pkt_id", (0,0), 17)
    _set(s, "q_order", (0,0,0), 0)
    _set(s, "q_used", (0,0,0), 1)
    _set(s, "q_count", (0,0), 1)
    _set(s, "q_pid", (0,0,0), 17)
    _set(s, "q_src", (0,0,0), 0)
    _set(s, "q_dst", (0,0,0), 2) # relay 1 -> GCS 2
    _set(s, "q_type", (0,0,0), 0)
    _set(s, "q_seq", (0,0,0), 123)
    _set(s, "q_entries", (0,0,0), 1)
    _set(s, "q_word0", (0,0,0,0), (3 << 12))
    _set(s, "q_word1", (0,0,0,0), 1)
    _set(s, "q_expiry", (0,0,0), 10_000_000)
    _set(s, "q_visited", (0,0,0), 1)
    _set(s, "rx_lock", (0,1), 0)
    _set(s, "rx_sig", (0,1), 10.0)
    _set(s, "rx_interf", (0,1), 0.0)
    _set(s, "gain", (0,0,1), 1.0)
    return net


def test_full_relay_queue_must_not_ack_unaccepted_packet():
    net=_fixture(qcap=1)
    s=net.data
    _set(s, "q_order", (0,1,0), 0)
    _set(s, "q_used", (0,1,0), 1)
    _set(s, "q_count", (0,1), 1)
    wp.launch(_end_tx, dim=1, inputs=[net.state,net.dims], device="cpu")
    assert int(s["stats_drop"].numpy()[0]) == 1
    assert int(s["q_count"].numpy()[0,1]) == 1
    assert int(s["state"].numpy()[0,0]) == ST_WAIT_ACK
    assert int(s["state"].numpy()[0,1]) != ST_SIFS, "UavNetSim: relay has not admitted DATA -> no ACK"


def test_relay_queue_with_room_admits_then_acks():
    net=_fixture(qcap=2)
    s=net.data
    wp.launch(_end_tx, dim=1, inputs=[net.state,net.dims], device="cpu")
    assert int(s["stats_drop"].numpy()[0]) == 0
    assert int(s["q_count"].numpy()[0,1]) == 1
    assert int(s["state"].numpy()[0,1]) == ST_SIFS


def test_sender_retains_packet_until_later_relay_admission():
    """Forced retransmission after congestion clears; not an MAC scheduler test."""
    net=_fixture(qcap=1)
    s=net.data
    _set(s, 'q_order', (0,1,0), 0)
    _set(s, 'q_used', (0,1,0), 1)
    _set(s, 'q_count', (0,1), 1)
    wp.launch(_end_tx, dim=1, inputs=[net.state,net.dims], device='cpu')
    assert int(s['q_count'].numpy()[0,0]) == 1
    assert int(s['state'].numpy()[0,1]) != ST_SIFS

    # Drain the full relay; re-send the SAME source frame by forced fixture.
    _set(s, 'q_used', (0,1,0), 0)
    _set(s, 'q_count', (0,1), 0)
    _set(s, 'state', (0,0), ST_TX)
    _set(s, 'rx_lock', (0,1), 0)
    wp.launch(_end_tx, dim=1, inputs=[net.state,net.dims], device='cpu')
    assert int(s['q_count'].numpy()[0,1]) == 1
    assert int(s['q_count'].numpy()[0,0]) == 1  # until actual MAC ACK
    assert int(s['state'].numpy()[0,1]) == ST_SIFS
