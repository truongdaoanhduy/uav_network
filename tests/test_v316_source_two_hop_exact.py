"""RED→GREEN actual upstream two-hop original SimPy MAC/PHY vs Warp DSDV.

This test MUST demand source event trace equality, not just a one-hop success
or identical PDR. Equal initial backoff, same 312us DATA and 120us ACK frames.
"""
from pathlib import Path
import pytest
import warp as wp
from scripts.gpu.audit_v315_mac_traces import run_case

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])

@pytest.mark.parametrize('device',DEVICES)
def test_two_hop_source_ack_data_overlap_exact_packet_trace(device):
    c=run_case(num_hops=2,device=device)
    assert c['source_same_radio_ack_data_overlap_us']==72
    assert c['source_mac_ack_timeout_us'][0]==552
    assert c['source_failed_ack'][0]['time_us']==502
    assert c['source_failed_ack'][0]['sinr_db']==pytest.approx(2.2152731265,abs=1e-4)
    assert c['data_tx_source']==c['data_tx_warp']
    assert c['ack_tx_source']==c['ack_tx_warp']
    assert c['warp_same_radio_ack_data_overlap_us']==72

@pytest.mark.parametrize('device',DEVICES)
def test_first_ack_source_self_overlap_2_215db_causes_identical_rx_fail(device):
    # Original Channel._evaluate at t=502us: 72us overlap on 120us ACK.
    c=run_case(num_hops=2,device=device,stop_us=503)
    assert c['source_same_radio_ack_data_overlap_us']==72
    assert c['warp_same_radio_ack_data_overlap_us']==72
    assert c['source_failed_ack'][0]['time_us']==502
    assert c['warp_direct_ack_phy_fail']==1
    assert c['warp_direct_ack_phy_success']==0
    assert c['warp_direct_ack_last_sinr_db'][0]==pytest.approx(
        c['source_failed_ack'][0]['sinr_db'],abs=3e-4)
    assert c['warp_overflow_at_stop']==0
