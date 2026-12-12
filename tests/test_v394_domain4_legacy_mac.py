"""D4-20: deprecated Warp V54 MAC CCA aggregation and correct queue-owner pop."""
import warp as wp
from zhang_xue.gpu.runtime import WarpSevenRadioNetwork
from zhang_xue.gpu.state import NetworkBuffers,TX,IDLE,DATA
from zhang_xue.gpu.mac_functions import _busy,_qpop_slot

@wp.kernel
def _cca_and_queue(s:NetworkBuffers,out:wp.array(dtype=wp.int32)):
    s.state[0,0]=TX
    s.state[0,1]=TX
    s.state[0,2]=IDLE
    s.gain[0,0,2]=0.6
    s.gain[0,1,2]=0.6
    out[0]=1 if _busy(s,0,2,1.0,1.0) else 0
    s.q_head[0,3]=0
    s.q_count[0,3]=2
    s.q_type[0,3,0]=DATA
    s.q_type[0,3,1]=DATA
    s.q_pid[0,3,0]=101
    s.q_pid[0,3,1]=102
    s.active_slot[0,3]=1
    _qpop_slot(s,0,3,int(s.active_slot[0,3]))
    out[1]=int(s.q_count[0,3])
    out[2]=int(s.q_head[0,3])
    out[3]=int(s.q_pid[0,3,1])

def test_d4_20_legacy_mac_source_sum_cca_and_nonhead_ack_pop():
    n=WarpSevenRadioNetwork(1,device='cpu')
    out=wp.zeros(4,dtype=wp.int32,device='cpu')
    wp.launch(_cca_and_queue,1,inputs=[n.state,out],device='cpu')
    assert out.numpy().tolist()==[1,1,1,101]
