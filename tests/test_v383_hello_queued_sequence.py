from zhang_xue.gpu.network_view_v411_v312_hello_due import NV411_v312_hello_due_0,NV411_v312_hello_due_1
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,NEVER_US,ST_TX
from zhang_xue.gpu.kernels.routing_v312 import _v312_hello_due

@wp.kernel
def generate_backlog(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=s.tx_arrival_next),d,e,0,0)
    s.now[e]=500000
    _v312_hello_due(NV411_v312_hello_due_0(dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,hello_pending=s.hello_pending,hello_rng=s.hello_rng,next_pid=s.next_pid,overflow=s.overflow,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_seq=s.route_seq,stats_control_generated_v312=s.stats_control_generated_v312),NV411_v312_hello_due_1(tx_arrival_next=s.tx_arrival_next),d,e,0,500000)

def test_distinct_queued_hello_packets_keep_their_generation_sequence_at_real_tx():
    n=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,device='cpu',
        routing_profile='neighbor82',neighbor82_v377=True,enable_peer_telemetry=True)
    n.data['hello_due'].fill_(NEVER_US)
    wp.launch(generate_backlog,dim=1,inputs=[n.state,n.dims],device='cpu')
    assert n.data['dsdv_ctrl_count'].numpy()[0,0]==2
    seen=[];frames=set()
    for _ in range(100):
        n.step(duration_us=40,max_events=10000)
        if int(n.data['state'].numpy()[0,0])==ST_TX:
            key=int(n.data['tx_pkt_id'].numpy()[0,0])
            if key not in frames:
                frames.add(key);seen.append(int(n.data['hello_dv_seq'].numpy()[0,0,0]))
    assert seen==[1,2]
