"""Differential exact source Channel._evaluate: three transmissions, ACK sidecar and late strong DATA."""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
from pathlib import Path
import sys
import math
import pytest
import numpy as np
import simpy
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, NEVER_US, ST_IDLE, ST_TX, UAVNETSIM_TX_POWER_W, UAVNETSIM_NOISE_W
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319, _source_frame_sinr_v319

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/UavNetSim'))
from phy.channel import Transmission, Channel
from utils import config
class Node:
    def __init__(self,i,x):self.identifier=i;self.coords=(float(x),0.0,50.0)
class Air:
    def has_line_of_sight(self,a,b):return True
class Bus:
    def publish(self,*args,**kwargs):pass
class M:
    def record_phy_result(self,success,collided):pass
class Sim:
    def __init__(self,env):
        self.env=env;self.airspace=Air();self.drones=[Node(0,100),Node(1,0),Node(2,10),Node(3,200)]
        self.event_bus=Bus();self.metrics=M()

def source_sinrs():
    prev=config.CHANNEL_MODE
    config.CHANNEL_MODE='a2a'
    try:
        env=simpy.Environment()
        ch=Channel(env,Sim(env))
        ts=[
            Transmission(101,None,0,(1,),0,0.1,0.0,300.0),
            Transmission(102,None,2,(1,),0,0.1,60.0,260.0),
            Transmission(201,None,0,(1,),0,0.1,80.0,180.0),
        ]
        ch.transmissions=ts
        return [ch._evaluate(t,1)[0] for t in ts]
    finally:
        config.CHANNEL_MODE=prev

@wp.kernel
def source_three_frame_timeline(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    s.now[e]=0
    s.state[e,0]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(1)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,60,float(UAVNETSIM_TX_POWER_W))
    s.state[e,2]=wp.int8(ST_TX)
    s.next_hop[e,2]=wp.int8(1)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,80,float(UAVNETSIM_TX_POWER_W))
    s.direct_ack_end[e,0]=180
    s.direct_ack_dst[e,0]=wp.int8(1)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,180,float(UAVNETSIM_TX_POWER_W))
    ack=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,1,100,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,2]=float(4.3429448190325175)*wp.log(ack)
    s.direct_ack_end[e,0]=NEVER_US
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,260,float(UAVNETSIM_TX_POWER_W))
    strong=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,2,1,0,200,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,1]=float(4.3429448190325175)*wp.log(strong)
    s.state[e,2]=wp.int8(ST_IDLE)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,300,float(UAVNETSIM_TX_POWER_W))
    weak=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,0,300,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,0]=float(4.3429448190325175)*wp.log(weak)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_unmodified_original_channel_weighted_SINR_all_frames_with_direct_ack(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('No CUDA')
    source=source_sinrs()
    n=WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,q_cap=8,device=device,routing_profile='dsdv')
    xs=[100.0,0.0,10.0,200.0]
    g=np.zeros((1,4,4),dtype=np.float32)
    g0=(299792458.0/(2.4e9*4*math.pi))**2
    for i in range(4):
        for j in range(4):
            if i!=j:g[0,i,j]=g0/max(1.0,abs(xs[i]-xs[j]))**2
    n.set_channel_gain(g)
    out=wp.zeros((1,3),device=device,dtype=wp.float32)
    wp.launch(source_three_frame_timeline,dim=1,inputs=[n.state,n.dims,out],device=device)
    observed=out.numpy()[0]
    for i in range(3):
        assert float(observed[i])==pytest.approx(float(source[i]),abs=0.002), (device,i,observed,source)
