"""V308 TRUE CPU/Warp relay-queue-full custody-ACK comparison; no fake runtime methods.

Scientific scope: UavNetSim routing-layer hop-admission ACK, not IEEE 802.11 MAC.
"""
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_IDLE, ST_TX, ST_SIFS, PKT_DATA
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.communication.common import Packet, PKT_DATA as CPU_DATA, PACKET_TTL_US, ST_IDLE as CPU_IDLE, ST_SIFS_ACK
from zhang_xue.communication.network import SevenRadioCsmaCaNetwork

@wp.kernel
def _finish_v308_packet(s: NetworkBuffersV67, d: SimDimsV67):
    _finish_tx_v67(s,d,0,0,1e-12,3.9810717)

def put(net,key,idx,value):
    wp.to_torch(net.data[key])[idx]=value

def warp_fixture(device,full):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=1 if full else 2,device=device)
    for name,idx,value in [
        ("now",(0,),1000),("state",(0,0),ST_TX),("state",(0,1),ST_IDLE),
        ("active_slot",(0,0),0),("next_hop",(0,0),1),("tx_pkt_id",(0,0),17),
        ("q_order",(0,0,0),0),("q_used",(0,0,0),1),("q_count",(0,0),1),
        ("q_pid",(0,0,0),17),("q_src",(0,0,0),0),
        ("q_dst",(0,0,0),2),("q_type",(0,0,0),PKT_DATA),
        ("q_seq",(0,0,0),1),("q_entries",(0,0,0),1),
        ("q_word0",(0,0,0,0),4096),("q_word1",(0,0,0,0),1),
        ("q_expiry",(0,0,0),10_000_000),("q_visited",(0,0,0),1),
        ("rx_lock",(0,1),0),("rx_sig",(0,1),10.0),
        ("rx_interf",(0,1),0.0),("gain",(0,0,1),1.0),
    ]:put(n,name,idx,value)
    if full:
        for name,idx,value in [
            ("q_order",(0,1,0),0),("q_used",(0,1,0),1),
            ("q_count",(0,1),1),
        ]:put(n,name,idx,value)
    return n

def cpu_fixture(full,flag=True):
    n=SevenRadioCsmaCaNetwork(num_uavs=2,queue_cap=1 if full else 2,
        tx_power_w=0.1,buildings=(),blackout_centers=(),
        cpu_ack_requires_relay_admission_optin=flag)
    n.reset(np.array([[0.,0.,50.],[100.,0.,50.],[200.,0.,0.]]),episode_id=1)
    n.radios[0].active_next_hop=1
    if full:
        d=Packet(pkt_id=99,episode_id=1,pkt_type=CPU_DATA,app_src=1,app_dst=2,
            app_seq=99,create_us=0,expire_us=PACKET_TTL_US)
        assert n._enqueue_packet_internal(1,d)
    n.radios[1].mac_state=CPU_IDLE
    return n

def packet():
    return Packet(pkt_id=17,episode_id=1,pkt_type=CPU_DATA,app_src=0,app_dst=2,
        app_seq=1,create_us=0,expire_us=PACKET_TTL_US,visited_mask=1)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
@pytest.mark.parametrize("full", [True,False])
def test_v308_cpu_gpu_hop_admission_ACK_parity(device,full):
    if device!="cpu" and not wp.is_cuda_available():pytest.skip("CUDA unavailable")
    g=warp_fixture(device,full)
    c=cpu_fixture(full,flag=True)
    wp.launch(_finish_v308_packet,dim=1,inputs=[g.state,g.dims],device=device)
    c._handle_rx_frame(rx=1,prev_hop=0,pkt=packet())
    g_state=int(g.data["state"].numpy()[0,1])
    c_acked=c.radios[1].mac_state==ST_SIFS_ACK
    assert (g_state==ST_SIFS)==c_acked== (not full)
    assert int(g.data["stats_drop"].numpy()[0])==(1 if full else 0)
    assert (17 in c.radios[1].dedup_ids)==(not full)
    assert int(g.data["q_count"].numpy()[0,1])==(1 if full else 1)
    if full:
        assert c.radios[1].ack_pend_pkt_id==-1
    else:
        assert c.radios[1].ack_pend_pkt_id==17
