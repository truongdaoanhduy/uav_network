"""D4-18: relay copy must retain original DATA PID without consuming next_pid."""
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,ST_TX
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.event_finish_v383 import _finish_tx_v67

@wp.kernel
def _relay_once(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    s.now[0]=1000
    origin_slot=_qpush_v67(s,d,0,0,PKT_DATA,900,0,2,123,10000000,wp.uint32(1),0,1)
    s.active_slot[0,0]=wp.int16(origin_slot)
    s.q_upstream_ttl[0,0,origin_slot]=wp.uint16(1)
    s.next_hop[0,0]=wp.int8(1)
    s.tx_pkt_id[0,0]=900
    s.state[0,0]=wp.int8(ST_TX)
    s.deadline[0,0]=1000
    s.frame_tx_power[0,0]=0.1
    s.tx_power_current[0]=0.1
    s.gain[0,0,1]=1.e-8
    # A decoded source frame before application ACK handling. Index n+rx.
    s.rx_rf_exposure_v383[0,d.n_radio+1]=1.e-4
    s.rx_interf_energy[0,d.n_radio+1]=0.0
    before=s.next_pid[0]
    _finish_tx_v67(s,d,0,0,1.e-12,4.0)
    out[0]=int(before)
    out[1]=int(s.next_pid[0])
    out[2]=int(s.q_count[0,1])
    out[3]=int(s.q_pid[0,1,0])
    out[4]=int(s.overflow[0])


def test_d4_18_relay_preserves_source_packet_id_and_next_pid():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,
          device='cpu',routing_profile='dsdv')
    out=wp.zeros(5,dtype=wp.int32,device='cpu')
    wp.launch(_relay_once,1,[n.state,n.dims,out],device='cpu')
    values=out.numpy().tolist()
    assert values[2:]==[1,900,0],values
    assert values[0]==values[1],values
