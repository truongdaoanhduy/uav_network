"""Deterministic 50-seed UavNetSim original CsmaCa versus Warp DSDV test.

Covers resumed frozen backoff after PHY ACK busy interval; the matching
original source calls CsmaCa.mac_send only once on the packet.
"""
import pytest
import warp as wp
from tests.test_v316_original_multiflow_source_parity import replay


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_original_source_hidden_terminal_backoff_50_random_seeds(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable, rerun during GPU verification")
    for seed in range(130,180):
        src,got,ack_src,ack_warp,delivered,stats=replay(device,seed=seed)
        assert got==src,(seed,"data",src,got)
        assert ack_warp==ack_src,(seed,"ack",ack_src,ack_warp)
        assert delivered==stats["stats_gcs"],(seed,"gcs",delivered,stats)
        assert stats["overflow"]==0,(seed,"overflow",stats)
