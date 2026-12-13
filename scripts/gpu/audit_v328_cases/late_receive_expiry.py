"""V328 CPU audit: inbound packet crosses 10s lifetime while in flight.

Pinned UavNetSim Drone.receive and Dsdv.packet_reception don't check
packet.creation_time+packet.deadline on PHY arrival. Only feed_packet
checks before SEND; Warp V327 checks expiry again before delivery.
This produces a different GCS PDR for a packet sent before, received after TTL.
"""
from zhang_xue.gpu.network_view_v411_qpush_v67 import NV411_qpush_v67_0,NV411_qpush_v67_1,NV411_qpush_v67_2
import sys
from pathlib import Path
from types import SimpleNamespace
import queue
import numpy as np
import simpy
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,PKT_DATA,ST_TX,NEVER_US
from zhang_xue.gpu.kernels.mac_v67 import _qpush_v67
from zhang_xue.gpu.kernels.events_v67 import _finish_tx_v67
from zhang_xue.gpu.state_v67 import UAVNETSIM_NOISE_W,UAVNETSIM_SNR_TH_LIN

UP=Path(__file__).resolve().parents[3]/'third_party/UavNetSim'
sys.path.insert(0,str(UP))
from entities.packet import DataPacket
from routing.dsdv.dsdv import Dsdv

class Counter:
    def __init__(self):
        self.datapacket_arrived=set()
        self.delivered=0
    def calculate_metrics(self,p):
        self.datapacket_arrived.add(p.packet_id)
        self.delivered+=1


def original_late_reception():
    env=simpy.Environment(initial_time=10_000_100)
    src=SimpleNamespace(identifier=0)
    gcs=SimpleNamespace(identifier=1,sleep=False,transmitting_queue=queue.Queue(),
          max_queue_size=200)
    metric=Counter()
    sim=SimpleNamespace(env=env,drones=[src,gcs],metrics=metric)
    p=DataPacket(src,gcs,0,43,312*2,sim,1)
    # Valid transmission can start at t=9,999,788 (before lifetime)
    # and complete at t=10,000,100. Pinned PHY calls DSDV RX then.
    handler=SimpleNamespace(my_drone=gcs,simulator=sim)
    receiver_generator=Dsdv.packet_reception(handler,p,src_drone_id=0)
    next(receiver_generator) # invokes calculate_metrics before ACK SIFS timeout
    return metric.delivered

@wp.kernel
def warp_late_finish(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    slot=_qpush_v67(NV411_qpush_v67_0(active_slot=s.active_slot,frozen=s.frozen,hello_rng=s.hello_rng,now=s.now,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq,pending_valid=s.pending_valid),NV411_qpush_v67_1(q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,state=s.state),NV411_qpush_v67_2(stats_drop=s.stats_drop,tx_arrival_next=s.tx_arrival_next),d,e,0,PKT_DATA,43,0,1,43,10_000_000,wp.uint32(1),0,1)
    s.active_slot[e,0]=wp.int16(slot)
    s.state[e,0]=wp.int8(ST_TX)
    s.now[e]=10_000_100
    s.deadline[e,0]=10_000_100
    s.next_hop[e,0]=wp.int8(1)
    s.tx_pkt_id[e,0]=43
    s.q_upstream_ttl[e,0,slot]=wp.uint16(1)
    s.dsdv_purge_due[e,0 + 2*d.n_radio]=1
    s.tx_power_current[e]=0.1
    _finish_tx_v67(s,d,e,0,float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN))
    out[0]=int(s.stats_gcs[e])
    out[1]=int(s.stats_ttl[e])
    out[2]=int(s.direct_ack_due[e,1])


def main():
    source_gcs=original_late_reception()
    net=WarpCompressedRadioNetworkV67(
        1,num_uavs=1,grid_w=2,q_cap=8,k_entries=1,
        routing_profile="dsdv",source_multichannel=True,device="cpu")
    gains=np.zeros((1,2,2),np.float32)
    gains[0,0,1]=gains[0,1,0]=1e-6
    net.set_channel_gain(gains)
    out=wp.zeros((3,),dtype=wp.int32,device="cpu")
    wp.launch(warp_late_finish,dim=1,inputs=[net.state,net.dims,out],device="cpu")
    warp_gcs,warp_ttl,ack_due=map(int,out.numpy().tolist())
    print("SOURCE_GCS_LATE_PACKET_DELIVERED",source_gcs)
    print("WARP_GCS_LATE_PACKET_DELIVERED",warp_gcs)
    print("WARP_TTL_DROP",warp_ttl,"SOURCE_PHY_ACK_SCHEDULED",ack_due)
    assert source_gcs==1 and warp_gcs==0 and warp_ttl==1
    print("CONFIRMED_SOURCE_V327_RX_DEADLINE_DIVERGENCE")


if __name__=="__main__":main()
