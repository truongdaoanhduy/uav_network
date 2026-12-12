"""CPU regressions for the V399 one-hop guard and ordinary DSDV custody."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, PKT_DATA, ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.event_finish_v383 import _finish_tx_v67
from scripts.gpu.one_hop_world_v365 import _forbid_unselected_intermediate_relay_v365

@wp.kernel
def _prepare_revisit(s: NetworkBuffersV67, d: SimDimsV67, ttl: int):
    # Reachable DSDV path: source 1 -> node 0 -> node 1, destination 2.
    # The second transmission has TTL 2, strictly below drop threshold 4.
    s.now[0] = 1000
    slot = _qpush_v67(s,d,0,0,PKT_DATA,900,1,2,123,10000000,wp.uint32(3),1,1)
    s.active_slot[0,0] = wp.int16(slot)
    s.q_upstream_ttl[0,0,slot] = wp.uint16(ttl)
    s.next_hop[0,0] = wp.int8(1)
    s.tx_pkt_id[0,0] = 900
    s.state[0,0] = wp.int8(ST_TX)
    s.deadline[0,0] = 1000
    s.frame_tx_power[0,0] = 0.1
    s.tx_power_current[0] = 0.1
    s.gain[0,0,1] = 1.e-8
    s.rx_rf_exposure_v383[0,d.n_radio+1] = 1.e-4
    s.rx_interf_energy[0,d.n_radio+1] = 0.0

@wp.kernel
def _finish_revisit(s: NetworkBuffersV67, d: SimDimsV67):
    _finish_tx_v67(s,d,0,0,1.e-12,4.0)

@pytest.mark.parametrize('one_hop', [False, True])
@pytest.mark.parametrize('ttl', [2, 4])
def test_dsdv_natural_visited_mask_is_distinct_from_one_hop(one_hop, ttl):
    n = WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    wp.launch(_prepare_revisit,1,[n.state,n.dims,ttl],device='cpu')
    if one_hop:
        failed = wp.zeros(1,dtype=wp.uint8,device='cpu')
        wp.launch(_forbid_unselected_intermediate_relay_v365,(1,3),[n.state,n.dims,failed],device='cpu')
    wp.launch(_finish_revisit,1,[n.state,n.dims],device='cpu')
    got = {k: int(n.data[k].numpy()[0,1] if k=='q_count' else n.data[k].numpy()[0]) for k in ['q_count','stats_loop','stats_ttl','overflow']}
    want = {'q_count':0,'stats_loop':1,'stats_ttl':0,'overflow':0} if one_hop else {'q_count':1,'stats_loop':0,'stats_ttl':0,'overflow':0}
    if ttl == 4:
        want = {'q_count':0,'stats_loop':0,'stats_ttl':1,'overflow':0}
    assert got == want
    if not one_hop and ttl < 4:
        assert int(n.data['q_pid'].numpy()[0,1,0]) == 900
        assert int(n.data['q_upstream_ttl'].numpy()[0,1,0]) == 2
