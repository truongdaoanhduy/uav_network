"""Real Warp PHY loss: DATA is actually sent, never decoded, fully TTL-matured PDR=0."""
import numpy as np
import warp as wp
from tests.test_v337_tx_packet_power_audit import _network_for_data,_copy_cell
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_TTL_US
from zhang_xue.gpu.kernels.pdr_v251 import pdr_offer_v251
from zhang_xue.gpu.metrics_v312 import read_uavnetsim_gcs_metrics_v312

@wp.kernel
def _register_original_failure_v394(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    pdr_offer_v251(s.pdr_cohort_v308_enabled,s.pdr_expiry,s.pdr_expiry_v308,s.pdr_gcs_offered,s.pdr_invalid,s.pdr_offer_idx,s.pdr_seq,s.pdr_seq_v308,e,0,1,s.now[e]+PKT_TTL_US)


def test_actual_zero_gain_radio_transmission_expires_and_pdr_zero():
    net=_network_for_data()
    net.dims.enable_pdr_audit=1
    net.data['pdr_cohort_v308_enabled'].fill_(1)
    _copy_cell(net,'q_expiry',(0,0,0),PKT_TTL_US)
    wp.launch(_register_original_failure_v394,1,inputs=[net.state,net.dims],device='cpu')
    net.set_channel_gain(np.zeros((1,2,2),dtype=np.float32))
    net.step(duration_us=1_000_000,max_events=10000)
    before=read_uavnetsim_gcs_metrics_v312(net)['rows'][0]
    assert int(net.data['tx_airtime'].numpy()[0,0])>0
    assert before['generated_to_gcs']==1 and before['delivered_to_gcs']==0
    assert before['pdr_matured_at_cutoff'] is False
    for _ in range(10):
        net.step(duration_us=1_000_000,max_events=10000)
    after=read_uavnetsim_gcs_metrics_v312(net)['rows'][0]
    assert int(net.data['stats_gcs'].numpy()[0])==0
    assert int(net.data['stats_retry'].numpy()[0])>0
    assert after['generated_to_gcs']==1 and after['delivered_to_gcs']==0
    assert after['active_unmatured_cohorts_in_ring']==0
    assert after['pdr_matured_at_cutoff'] is True
    assert after['pdr_percent_at_cutoff']==0.
