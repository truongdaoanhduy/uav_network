"""V323 differential UavNetSim SOURCE Channel._evaluate/is_busy_for vs NVIDIA Warp.

Original upstream code imported unchanged. Tests all non-overlapping 1,6,11
and co-channel CCA/SINR, not just numerical thresholds.
"""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
from pathlib import Path
import math,sys
import numpy as np
import simpy,pytest,warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,UAVNETSIM_TX_POWER_W,UAVNETSIM_CCA_W,UAVNETSIM_NOISE_W
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319,_source_frame_sinr_v319,_busy_v67
UP=Path(__file__).resolve().parents[1]/'third_party/UavNetSim'
sys.path.insert(0,str(UP))
from phy.channel import Channel, Transmission
from utils import config

class Node:
    def __init__(self,i,x):self.identifier=i;self.coords=(float(x),0.,50.)
class Air:
    def has_line_of_sight(self,a,b):return True
class Bus:
    def publish(self,*a,**k):pass
class Metrics:
    def record_phy_result(self,*a):pass
class Sim:
    def __init__(self,env):
        self.env=env;self.airspace=Air();self.drones=[Node(0,100),Node(1,0),Node(2,10)]
        self.event_bus=Bus();self.metrics=Metrics()

@wp.kernel
def exercise_source_multichannel(s:NetworkBuffersV67,d:SimDimsV67,ch_a:int,ch_b:int,ans:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.state[e,2]=wp.int8(ST_TX)
    s.dsdv_purge_due[e,0 + 2*d.n_radio]=wp.int32(ch_a)
    s.dsdv_purge_due[e,2 + 2*d.n_radio]=wp.int32(ch_b)
    s.next_hop[e,0]=wp.int8(1)
    s.next_hop[e,2]=wp.int8(1)
    s.q_count[e,1]=wp.uint8(1)
    s.q_order[e,1,0]=wp.uint8(0)
    s.q_used[e,1,0]=wp.uint8(1)
    # A real queued packet must be live and routable to be the CCA owner.
    s.q_expiry[e,1,0]=wp.int32(400)
    s.route_hop[e,1,0]=wp.int8(0)
    s.route_expiry[e,1,0]=wp.int32(400)
    s.q_expiry[e,1,0 + 2*d.q_cap]=wp.int32(ch_a)
    s.now[e]=0
    s.rx_interf_last_us[e,0]=0
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,200,float(UAVNETSIM_TX_POWER_W))
    ratio=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,0,200,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    ans[e,0]=4.3429448190325175*wp.log(ratio)
    ans[e,1]=float(_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,1,float(UAVNETSIM_TX_POWER_W),float(UAVNETSIM_CCA_W)))

def source_result(a,b):
    prev=config.CHANNEL_MODE
    config.CHANNEL_MODE='a2a'
    try:
        env=simpy.Environment()
        sim=Sim(env);channel=Channel(env,sim)
        t0=Transmission(1,None,0,(1,),a,0.1,0.,200.)
        t2=Transmission(2,None,2,(1,),b,0.1,0.,200.)
        channel.transmissions=[t0,t2]
        sinr=channel._evaluate(t0,1)[0]
        busy=channel.is_busy_for(sim.drones[1],a)
        return sinr,bool(busy)
    finally:config.CHANNEL_MODE=prev
