import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_DIFS,PKT_DATA
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67,_source_attempt_bucket_v318
from zhang_xue.gpu.kernels.routing_v312 import _v315_ctrl_enqueue
from zhang_xue.gpu.kernels.events_v67 import _prepare_starts_v93

@wp.kernel
def draw(s:NetworkBuffersV67,d:SimDimsV67,scenario_kind:int,out:wp.array(dtype=wp.int32)):
    s.route_expiry[0,0,1]=1000000;s.route_hop[0,0,1]=wp.int8(1)
    if scenario_kind<2:_v315_ctrl_enqueue(s,d,0,0,-1,1)
    if scenario_kind>0:
        _qpush_v67(s,d,0,0,PKT_DATA,1,0,1,1,10000000,wp.uint32(1),0,0)
        if scenario_kind==1:
            b=_source_attempt_bucket_v318(s,0,0,0,1,0)
            s.source_attempt_key[0,0,0,b]=1;s.source_attempt_expiry[0,0,0,b]=1000000
            s.source_attempt_count[0,0,0,b]=wp.uint8(4)
    if scenario_kind==2:s.retries[0,0]=wp.uint8(4)
    s.state[0,0]=wp.int8(ST_DIFS);s.deadline[0,0]=0
    _prepare_starts_v93(s,d,0,0,.1,1e-8)
    out[0]=s.deadline[0,0]

def wait(scenario_kind):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    o=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(draw,1,inputs=[n.state,n.dims,scenario_kind,o],device='cpu')
    return o.numpy()[0]

def test_older_hello_does_not_use_unrelated_data_attempt_counter():assert wait(0)==wait(1)

def test_new_data_does_not_inherit_unowned_stale_retry_count():assert wait(2)==wait(3)
