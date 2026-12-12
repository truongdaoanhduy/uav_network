"""G05 tiny SOURCE-vs-Warp MAC timeline oracles from pinned UavNetSim.

Keep original upstream test implementations intact. The new close-gate runner
calls this file plus the fresh full-flow suite, and separate G05 CCA probes.
"""
from tests import test_v308_upstream_simpy_timeline_parity as source
from tests import test_v315_mac_packet_trace_exact as exact
from tests.test_v354_g05_dcf_channel import g05_probe_channel
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
import warp as wp


def test_source_unicast_data_sifs_mac_ack_exact_timeline():
    source.test_s1_single_hop_clean_unicast('cpu',1,20,312)


def test_source_beb_ack_timeout_cw_range_and_exhausted_retransmit():
    # S4 documents legacy TTL mismatch; current DSDV upstream TTL is updated
    # on every transmission attempt in _start_v67 separately.
    source.test_s4_ack_loss_beb_cw_and_ttl_divergence('cpu')


def test_source_dsdv_feed_poll_and_first_data_timestamp():
    exact.test_source_feed_packet_10us_poll_first_data_tx_matches_dsdv_warp('cpu')


def test_data_and_app_ack_prioritized_channel_respected_before_difs():
    for condition,expected in ((0,0),(1,0),(2,1),(3,1)):
        net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
            routing_profile='dsdv',source_multichannel=True,q_cap=8)
        out=wp.zeros(1,dtype=wp.int32,device='cpu')
        wp.launch(g05_probe_channel,dim=1,
            inputs=[net.state,net.dims,condition,out],device='cpu')
        assert int(out.numpy()[0])==expected
