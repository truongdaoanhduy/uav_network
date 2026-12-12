"""V328 source feed_packet EXACT expiry vs V327 Warp selection: regression audit."""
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
    slot=_qpush_v67(s,d,e,0,PKT_DATA,101,0,1,101,EXP,wp.uint32(1),0,1)
    s.route_hop[e,0,1]=wp.int8(1)
    s.route_expiry[e,0,1]=NEVER_US
    out[0]=_select_routable_slot_v67(s,d,e,0,EXP)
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
