"""V308 alias-free & fail-closed unit tests for GCS PDR Cohort Tracker (W=1/2/4)."""
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from zhang_xue.gpu.kernels.inject_v67 import inject_v67
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251, pdr_receive_v251
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67,
    PDR_RING_V308 as PDR_RING_V67,
    PKT_TTL_US,
)


@wp.kernel
def _k_offer(s: NetworkBuffersV67, src: int, seq: int, expiry: int):
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, src, seq, expiry)


@wp.kernel
def _k_receive(s: NetworkBuffersV67, src: int, seq: int, expiry: int):
    pdr_receive_v251(s.now,s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_received,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308, 0, src, seq, expiry)


@pytest.mark.parametrize("window", [1, 2, 4])
def test_v308_w1_w2_w4_same_tick_burst_no_alias(window):
    """W=1, W=2, W=4 offering W packets per UAV at the same timestamp must stay valid."""
    net = WarpCompressedRadioNetworkV67(
        1, num_uavs=6, grid_w=20, q_cap=64, k_entries=16,
        window_per_destination=window, enable_data_mule=False, device="cpu", pdr_cohort_v308_optin=True,
    )
    net.dims.enable_pdr_audit = 1
    s = net.data
    gen = s["ledger_gen"].numpy()
    for u in range(6):
        gen[0, u, u, :200] = np.arange(200, dtype=np.int16)
    wp.copy(s["ledger_gen"], wp.array(gen, dtype=wp.int16, device="cpu"))
    dst = wp.array(np.full((1, 6), 6, dtype=np.int32), dtype=wp.int32, device="cpu")
    for _ in range(window):
        wp.launch(inject_v67, dim=(1, 6), inputs=[net.state, net.dims, dst], device="cpu")
    assert int(s["pdr_gcs_offered"].numpy()[0]) == 6 * window
    assert not s["pdr_invalid"].numpy().any(), f"W={window} burst must not invalidate V308 PDR ring"


def test_v308_peer_gcs_interleaving_delta_seq_multiple_of_ring_no_alias():
    """Even when PEER/other-UAV traffic advances next_seq by exactly PDR_RING_V67,
    dedicated pdr_offer_idx guarantees zero aliasing (unlike naive seq % R)."""
    net = WarpCompressedRadioNetworkV67(1, num_uavs=6, grid_w=4, q_cap=64, window_per_destination=4, device="cpu", pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit = 1
    seq1 = 1
    exp1 = PKT_TTL_US
    wp.launch(_k_offer, dim=1, inputs=[net.state, 0, seq1, exp1], device="cpu")
    # Simulate (PDR_RING_V67 - 1) PEER or other-UAV packets advancing shared next_seq
    seq2 = seq1 + PDR_RING_V67
    exp2 = 500_000 + PKT_TTL_US
    assert (seq2 % PDR_RING_V67) == (seq1 % PDR_RING_V67)
    wp.launch(_k_offer, dim=1, inputs=[net.state, 0, seq2, exp2], device="cpu")
    assert not net.data["pdr_invalid"].numpy().any()
    # Out-of-order + duplicate receives
    wp.copy(net.data["now"], wp.array(np.array([600_000], dtype=np.int32), dtype=wp.int32, device="cpu"))
    wp.launch(_k_receive, dim=1, inputs=[net.state, 0, seq2, exp2], device="cpu")
    wp.launch(_k_receive, dim=1, inputs=[net.state, 0, seq2, exp2], device="cpu")
    wp.launch(_k_receive, dim=1, inputs=[net.state, 0, seq1, exp1], device="cpu")
    assert int(net.data["pdr_gcs_offered"].numpy()[0]) == 2
    assert int(net.data["pdr_gcs_received"].numpy()[0]) == 2
    assert not net.data["pdr_invalid"].numpy().any()


def test_v308_100ms_substepping_30s_zero_alias():
    """Sustained 10 Hz (100 ms) sub-stepping over 30 s has N_live = 100 <= 128 -> zero alias."""
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=4, q_cap=64, window_per_destination=4, device="cpu", pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit = 1
    seq = 1
    for step in range(300):
        t = step * 100_000
        wp.copy(net.data["now"], wp.array(np.array([t], dtype=np.int32), dtype=wp.int32, device="cpu"))
        exp = t + PKT_TTL_US
        wp.launch(_k_offer, dim=1, inputs=[net.state, 0, seq, exp], device="cpu")
        if step % 2 == 0:
            wp.launch(_k_receive, dim=1, inputs=[net.state, 0, seq, exp], device="cpu")
        seq += 1
    assert int(net.data["pdr_gcs_offered"].numpy()[0]) == 300
    assert int(net.data["pdr_gcs_received"].numpy()[0]) == 150
    assert not net.data["pdr_invalid"].numpy().any()


def test_v308_exact_boundary_and_fail_closed_overflow():
    """Exactly R live offers + exact-TTL reuse PASS; (R+1)-th live offer FAILS CLOSED."""
    net = WarpCompressedRadioNetworkV67(1, num_uavs=2, grid_w=4, q_cap=64, window_per_destination=4, device="cpu", pdr_cohort_v308_optin=True)
    net.dims.enable_pdr_audit = 1
    # Source 0: exactly R live offers within TTL -> valid
    for k in range(PDR_RING_V67):
        t = k * 50_000  # 0 .. 6.35 s < 10 s
        wp.launch(_k_offer, dim=1, inputs=[net.state, 0, k + 1, t + PKT_TTL_US], device="cpu")
    assert int(net.data["pdr_invalid"].numpy()[0, 0]) == 0
    # Reuse slot 0 at exact TTL expiry (born == old_expiry == PKT_TTL_US) -> valid
    wp.launch(_k_offer, dim=1, inputs=[net.state, 0, PDR_RING_V67 + 1, 2 * PKT_TTL_US], device="cpu")
    assert int(net.data["pdr_invalid"].numpy()[0, 0]) == 0
    # Late arrival of expired packet 1 must neither count nor invalidate
    wp.copy(net.data["now"], wp.array(np.array([PKT_TTL_US], dtype=np.int32), dtype=wp.int32, device="cpu"))
    wp.launch(_k_receive, dim=1, inputs=[net.state, 0, 1, PKT_TTL_US], device="cpu")
    assert int(net.data["pdr_invalid"].numpy()[0, 0]) == 0
    assert int(net.data["pdr_gcs_received"].numpy()[0]) == 0

    # Source 1: R + 1 live offers within TTL -> MUST trigger fail-closed pdr_invalid = 1
    for k in range(PDR_RING_V67 + 1):
        t = k * 50_000  # (R+1)-th offer at 6.40 s < 10.0 s overwrites live slot 0
        wp.launch(_k_offer, dim=1, inputs=[net.state, 1, 1000 + k, t + PKT_TTL_US], device="cpu")
    assert int(net.data["pdr_invalid"].numpy()[0, 1]) == 1
