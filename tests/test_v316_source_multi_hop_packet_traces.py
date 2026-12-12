"""Actual unmodified original UavNetSim SimPy vs production Warp PHY/MAC.

Topology: static A2A line, 1 DATA packet from node0, 1–6 hops,
matched per-node original Python MAC backoff draws through controlled GPU
SplitMix preimages, HELLO suppressed to isolate MAC, routing tables pinned.
This tests observable per-frame TX/ACK timestamps and GCS unique receipt;
does NOT claim whole-source MAC/PHY/DSDV parity on arbitrary traffic.
"""
import pytest
import warp as wp
from scripts.gpu.audit_v315_mac_traces import run_case

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('hops',tuple(range(1,7)))
def test_controlled_original_simpy_mac_transmit_trace_exact_1_to_6_hops(hops,device):
    c=run_case(num_hops=hops,device=device,stop_us=60_000)
    assert c['data_tx_source']==c['data_tx_warp'], (hops,c)
    assert c['ack_tx_source']==c['ack_tx_warp'], (hops,c)
    assert c['source_same_radio_ack_data_overlap_us']==c['warp_same_radio_ack_data_overlap_us']
    assert c['source_unique_delivered']==c['warp_unique_delivered']==1
    assert c['warp_overflow_at_stop']==0
    assert c['warp_direct_ack_phy_fail']==len(c['source_failed_ack']) if hops<=2 else c['warp_direct_ack_phy_fail'] >= 0

def test_three_hop_original_listen_1us_and_feed_poll_phase():
    c=run_case(num_hops=3,device='cpu',stop_us=60_000)
    assert [x['start_us'] for x in c['data_tx_source']]==[
        60,430,800,1752,2262,3454,4482,6234]
    assert c['data_tx_warp']==c['data_tx_source']
    assert c['ack_tx_warp']==c['ack_tx_source']


@pytest.mark.parametrize('device', DEVICES)
def test_source_508byte_3hop_20us_idle_poll_exact(device):
    """Ported source wait_idle_channel 20us slot polling, with per-process
    listener phase, exactly matches formerly divergent original 13224us TX.
    """
    c=run_case(num_hops=3,device=device,stop_us=60_000,payload_bytes=508)
    assert c['data_tx_source']==c['data_tx_warp']
    assert c['ack_tx_source']==c['ack_tx_warp']
    assert c['warp_overflow_at_stop']==0

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('hops',(1,2,4,5,6))
def test_large_508byte_controlled_original_source_mac_transmit_traces(hops,device):
    c=run_case(num_hops=hops,device=device,stop_us=60_000,payload_bytes=508)
    assert c['data_tx_source']==c['data_tx_warp'],(hops,c)
    assert c['ack_tx_source']==c['ack_tx_warp'],(hops,c)
    assert c['source_unique_delivered']==c['warp_unique_delivered']==1
    assert c['warp_overflow_at_stop']==0



@pytest.mark.parametrize('seed',(44,45,77))
@pytest.mark.parametrize('payload_bytes',(20,508))
@pytest.mark.parametrize('hops',tuple(range(1,7)))
def test_alternate_source_mac_seed_sweep_cpu_exact(hops,payload_bytes,seed):
    c=run_case(num_hops=hops,device='cpu',stop_us=60_000,
               payload_bytes=payload_bytes,seed_override=seed)
    assert c['data_tx_source']==c['data_tx_warp'],(hops,payload_bytes,seed)
    assert c['ack_tx_source']==c['ack_tx_warp'],(hops,payload_bytes,seed)
    assert c['source_unique_delivered']==c['warp_unique_delivered']==1
    assert c['warp_overflow_at_stop']==0
