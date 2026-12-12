"""Pinned original UavNetSim / Warp exact mixed PHY ACK and DATA timeline parity.

The source bypasses MAC contention for direct PHY ACK and may transmit DATA
while its own direct ACK is still on-air. Parameterize 2/3-hop and 20/508B
without declaring all schedules equivalent.
"""
import pytest
from scripts.gpu.audit_v315_mac_traces import run_case

@pytest.mark.parametrize('num_hops',[2,3])
@pytest.mark.parametrize('payload_bytes',[20,508])
def test_mixed_ack_data_overlap_original_uavnetsim_exact_source_parity(num_hops,payload_bytes):
    r=run_case(num_hops=num_hops,device='cpu',payload_bytes=payload_bytes,
               stop_us=20_000)
    assert r['source_unique_delivered']==r['warp_unique_delivered']==1
    assert r['data_trace_exact'] is True
    assert r['ack_trace_exact'] is True
    assert len(r['data_tx_source'])==len(r['data_tx_warp'])
    assert len(r['data_tx_source'])>1
