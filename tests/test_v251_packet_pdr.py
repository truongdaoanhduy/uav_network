import numpy as np
import pytest

wp = pytest.importorskip("warp")

from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67, _qpush_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251, pdr_receive_v251
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, PKT_DATA, PKT_TTL_US, SimDimsV67


@wp.kernel
def _emulate_copy_and_receptions(s: NetworkBuffersV67, dims: SimDimsV67, mode: int):
    src = 0
    gcs = dims.gcs_id
    seq = s.q_seq[0, src, 0]
    expiry = s.q_expiry[0, src, 0]
    if mode == 0:
        # Relay preserves original source, sequence and expiry. The later
        # original-hop replay is not a second distinct application arrival.
        relay = 1
        slot = _qpush_v67(s, dims, 0, relay, PKT_DATA, 100, src, gcs, seq, expiry, wp.uint32(3), 1, 1)
        _deliver_data_v67(s, dims, 0, gcs, relay, slot, src, seq)
        _deliver_data_v67(s, dims, 0, gcs, src, 0, src, seq)
    elif mode == 1:
        s.now[0] = PKT_TTL_US
        _deliver_data_v67(s, dims, 0, gcs, src, 0, src, seq)


def _network_and_offers():
    network = WarpCompressedRadioNetworkV67(1, num_uavs=4, grid_w=2, q_cap=1)
    network.dims.enable_pdr_audit = 1
    data = network.data
    ledger = data["ledger_gen"].numpy()
    for u in range(3):
        ledger[0, u, u, 0] = 0
    wp.copy(data["ledger_gen"], wp.array(ledger, dtype=wp.int16, device="cpu"))
    # Source 2 has a full queue; its GCS offer is generated but rejected.
    q_count = wp.array(np.array([[0, 0, 1, 0, 0]], dtype=np.uint8), dtype=wp.uint8, device="cpu")
    wp.copy(data["q_count"], q_count)
    # src0→GCS, src1 silent (unused relay slot), src2→GCS, src3 silent.
    dest = wp.array(np.array([[4, -1, 4, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
    wp.launch(inject_v67, dim=(1, 4), inputs=[network.state, network.dims, dest], device="cpu")
    return network


@pytest.mark.parametrize("mode, received", [(0, 1), (1, 0)])
def test_pdr_counts_queued_and_rejected_offers_and_dedups_relay_and_retry(mode, received):
    net = _network_and_offers()
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [2]
    assert net.data["stats_drop"].numpy().tolist() == [1]
    wp.launch(_emulate_copy_and_receptions, dim=1, inputs=[net.state, net.dims, mode], device="cpu")
    assert net.data["pdr_gcs_received"].numpy().tolist() == [received]
    assert not net.data["pdr_invalid"].numpy().any()
    net.reset()
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [0]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [0]


def test_peer_destination_does_not_enter_gcs_data_cohort():
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=1)
    net.dims.enable_pdr_audit = 1
    ledger = net.data["ledger_gen"].numpy()
    ledger[0, 0, 0, 0] = 0
    wp.copy(net.data["ledger_gen"], wp.array(ledger, dtype=wp.int16, device="cpu"))
    dest = wp.array(np.array([[1, -1]], dtype=np.int32), dtype=wp.int32, device="cpu")
    wp.launch(inject_v67, dim=(1, 2), inputs=[net.state, net.dims, dest], device="cpu")
    assert net.data["q_count"].numpy().tolist() == [[1, 0, 0]]
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [0]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [0]


@wp.kernel
def _test_ring(s: NetworkBuffersV67, delivered: int):
    pdr_offer_v251(s, 0, 0, 1, PKT_TTL_US)
    pdr_offer_v251(s, 0, 0, 2, PKT_TTL_US + 11_000_000)
    s.now[0] = 11_000_000
    # Late old arrival must not match or invalidate after its TTL.
    pdr_receive_v251(s, 0, 0, 1, PKT_TTL_US)
    if delivered != 0:
        pdr_receive_v251(s, 0, 0, 2, PKT_TTL_US + 11_000_000)
    # Unsupported same-source burst aliases a still-live reservation.
    pdr_offer_v251(s, 0, 0, 3, PKT_TTL_US + 11_500_000)


@pytest.mark.parametrize("delivered", [False, True])
def test_ring_reuse_after_ttl_and_live_bucket_alias_invalidation(delivered):
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=2, q_cap=1)
    wp.launch(_test_ring, dim=1, inputs=[net.state, int(delivered)], device="cpu")
    assert net.data["pdr_gcs_offered"].numpy().tolist() == [3]
    assert net.data["pdr_gcs_received"].numpy().tolist() == [int(delivered)]
    assert net.data["pdr_invalid"].numpy().tolist() == [[int(not delivered), 0]]
