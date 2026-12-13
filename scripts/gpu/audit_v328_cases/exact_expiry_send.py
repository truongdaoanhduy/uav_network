"""V328 source feed_packet EXACT expiry vs V327 Warp selection: regression audit."""
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
from zhang_xue.gpu.network_view_v411_select_routable_slot_v67 import NV411_select_routable_slot_v67_0,NV411_select_routable_slot_v67_1
import simpy,queue,sys
from pathlib import Path
from types import SimpleNamespace
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,NEVER_US
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.events_v67 import _select_routable_slot_v67

UP=Path(__file__).resolve().parents[3]/'third_party/UavNetSim'
sys.path.insert(0,str(UP))
from entities.drone import Drone
from entities.packet import DataPacket

EXP=10_000_000

def source_feed_packet_at_exact_deadline():
    env=simpy.Environment(initial_time=EXP-10)
    src=SimpleNamespace(identifier=0)
    dst=SimpleNamespace(identifier=1)
    sim=SimpleNamespace(env=env,drones=[src,dst])
    pkt=DataPacket(src,dst,0,101,624,sim,1)
    q=queue.Queue()
    q.put(pkt)
    counter=[]
    def packet_coming(x):
        counter.append(int(env.now))
        yield env.timeout(1)
    sim.event_bus=SimpleNamespace(publish=lambda *a,**k:None)
    node=SimpleNamespace(identifier=0,env=env,simulator=sim,sleep=False,transmitting_queue=q,blocking=lambda:False,
          packet_coming=packet_coming)
    env.process(Drone.feed_packet(node))
    env.run(until=EXP+1)
    return counter,q.qsize()

@wp.kernel
def warp_select_packet_at_exact_expiry(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    s.now[e]=EXP
    slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,101,0,1,101,EXP,wp.uint32(1),0,1)
    s.route_hop[e,0,1]=wp.int8(1)
    s.route_expiry[e,0,1]=NEVER_US
    out[0]=_select_routable_slot_v67(NV411_select_routable_slot_v67_0(active_slot=s.active_slot,backoff_rem=s.backoff_rem,dsdv_purge_due=s.dsdv_purge_due,frozen=s.frozen,now=s.now,overflow=s.overflow,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order),NV411_select_routable_slot_v67_1(q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,stats_drop=s.stats_drop,stats_ttl=s.stats_ttl),d,e,0,EXP)
    out[1]=int(s.q_count[e,0])
    out[2]=int(s.stats_ttl[e])


def main():
    called,native_len=source_feed_packet_at_exact_deadline()
    net=WarpCompressedRadioNetworkV67(1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,device="cpu",routing_profile="dsdv",source_multichannel=True)
    out=wp.zeros((3,),dtype=wp.int32,device="cpu")
    wp.launch(warp_select_packet_at_exact_expiry,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    slot,count,ttl=map(int,out.numpy())
    print("SOURCE_STARTED_MAC",called,"SOURCE_QUEUE_REMAINING",native_len)
    print("WARP_SELECTED_PACKET_SLOT",slot,"WARP_QCOUNT",count,"WARP_EXPIRED_TTL_COUNT",ttl)
    assert called==[] and native_len==0 and slot==0 and count==1
    print("CONFIRMED_SOURCE_V327_EXACT_EXPIRY_SEND_ADMISSION_DIVERGENCE")

if __name__=="__main__":main()
