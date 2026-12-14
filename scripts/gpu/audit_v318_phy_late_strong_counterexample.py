"""Controlled unmodified UavNetSim Channel vs Warp first-RX-lock counterexample.

Audit-only: proves why source post-hoc overlap-weighted per-frame SINR differs from
GPU first-acquired-receiver-lock semantics for unequal-power overlapping senders.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
import json, math, sys
from pathlib import Path
import numpy as np
import simpy
import warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'third_party/UavNetSim'))
from phy.channel import Channel
from utils import config
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, UAVNETSIM_TX_POWER_W, UAVNETSIM_CCA_W, UAVNETSIM_NOISE_W, UAVNETSIM_SNR_TH_LIN
from zhang_xue.gpu.kernels.mac_v67 import _start_v67

class Node:
    def __init__(self,idx,x):
        self.identifier=idx
        self.coords=(float(x),0.,50.)
class Air:
    def has_line_of_sight(self,a,b):
        return True
class Bus:
    def __init__(self):self.events=[]
    def publish(self,name,t,**k):self.events.append({'name':name,'us':float(t),**k})
class Metrics:
    def __init__(self):self.receptions=[]
    def record_phy_result(self,success,collided):
        self.receptions.append((success,collided))
class Sim:
    def __init__(self,env):
        self.env=env;self.event_bus=Bus();self.airspace=Air()
        self.drones=[Node(0,100),Node(1,0),Node(2,10)]
        self.metrics=Metrics()
class Packet:
    def __init__(self,i,nb):
        self.packet_length=nb*8;self.packet_id=i;self.channel_id=0

@wp.kernel
def late_strong_receiver_lock(s: NetworkBuffersV67, dims: SimDimsV67):
    e=wp.tid()
    s.now[e]=0
    _start_v67(NV418_start_v67_0(ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_offer_pose=s.hello_offer_pose),NV418_start_v67_1(hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry),NV418_start_v67_2(route_hop=s.route_hop,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state),NV418_start_v67_3(stats_retransmit_started_v393=s.stats_retransmit_started_v393,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current),dims,e,0,300,1,0,101,
               float(UAVNETSIM_TX_POWER_W),float(UAVNETSIM_CCA_W),
               float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN),wp.uint32(0))
    s.now[e]=60
    _start_v67(NV418_start_v67_0(ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_offer_pose=s.hello_offer_pose),NV418_start_v67_1(hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry),NV418_start_v67_2(route_hop=s.route_hop,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state),NV418_start_v67_3(stats_retransmit_started_v393=s.stats_retransmit_started_v393,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current),dims,e,2,200,1,0,102,
               float(UAVNETSIM_TX_POWER_W),float(UAVNETSIM_CCA_W),
               float(UAVNETSIM_NOISE_W),float(UAVNETSIM_SNR_TH_LIN),wp.uint32(0))

def run(device='cpu'):
    previous=config.CHANNEL_MODE
    config.CHANNEL_MODE='a2a'
    try:
        env=simpy.Environment();sim=Sim(env);c=Channel(env,sim);c.create_inbox_for_receiver(1)
        c.transmit(Packet(101,75),0,[1])
        def later():
            yield env.timeout(60)
            c.transmit(Packet(102,50),2,[1])
        env.process(later());env.run(until=400)
        source_delivered=[r.packet.packet_id for r in c.inboxes[1].items]
        source_events=[z for z in sim.event_bus.events if z['name'].startswith('packet_rx')]
    finally:
        config.CHANNEL_MODE=previous
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,
         routing_profile='dsdv',enable_strongest_capture=True,
         overlap_weighted_sinr_optin=True,decouple_wait_ack=True)
    gain=np.zeros((1,3,3),dtype=np.float32)
    reference_gain=(299792458/2.4e9/(4*math.pi))**2
    for i,xi in [(0,100.),(1,0.),(2,10.)]:
        for j,xj in [(0,100.),(1,0.),(2,10.)]:
            if i!=j:gain[0,i,j]=reference_gain/max(1.,abs(xi-xj))**2
    n.set_channel_gain(gain)
    wp.launch(late_strong_receiver_lock,dim=1,inputs=[n.state,n.dims],device=device)
    lock=int(n.data['rx_lock'].numpy()[0,1])
    result={'source_commit':'c2703f24eb58cdb557a5f67ded5c7b0368a964ed',
        'case':'weak DATA from UAV0 at 0us, stronger DATA from UAV2 at 60us, both to UAV1',
        'source_delivered_ids':source_delivered,'source_reception_events':source_events,
        'warp_receiver_lock_sender_id_at_60us':lock,
        'warp_strong_sender_2_can_be_decoded':lock==2,
        'divergence_verified':(102 in source_delivered and lock!=2)}
    assert result['divergence_verified'], result
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=run(a.device);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
