import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67

@wp.kernel
def finish_hello(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    s.now[0]=328;s.state[0,0]=wp.int8(ST_TX)
    s.active_slot[0,0]=wp.int16(-1);s.next_hop[0,0]=wp.int8(-1)
    _finish_tx_v67(s,d,0,0,1e-12,4.0)
    out[0]=int(s.dsdv_feed_poll_phase[0,0])

def test_hello_completion_anchors_feed_poll_to_actual_completion_time():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(finish_hello,1,inputs=[n.state,n.dims,out],device='cpu')
    assert out.numpy().tolist()==[8]
