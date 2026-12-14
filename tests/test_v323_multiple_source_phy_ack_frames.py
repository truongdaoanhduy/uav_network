"""V323 multiple independent UavNetSim Channel PHY ACKs from one radio; channel-aware overlap."""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
from pathlib import Path
import sys,math
import pytest,numpy as np,warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,ST_IDLE,NEVER_US,UAVNETSIM_TX_POWER_W,UAVNETSIM_NOISE_W
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319,_source_frame_sinr_v319
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/UavNetSim'))
from phy.channel import Channel,Transmission
from utils import config
import simpy
class Node:
    def __init__(self,i,x):self.identifier=i;self.coords=(float(x),0.,50.)
class Air:
    def has_line_of_sight(self,*args):return True
class Bus:
    def publish(self,*args,**kw):pass
class Metrics:
    def record_phy_result(self,*a):pass
class Sim:
    def __init__(self,env):
        self.env=env
        self.airspace=Air()
        self.drones=[Node(0,100),Node(1,0),Node(2,10),Node(3,200)]
        self.event_bus=Bus()
        self.metrics=Metrics()
def original_sinrs():
    old=config.CHANNEL_MODE;config.CHANNEL_MODE='a2a'
    try:
        env=simpy.Environment(); ch=Channel(env,Sim(env))
        frames=[
            Transmission(100,None,0,(1,),1,.1,0.,300.),
            Transmission(101,None,0,(1,),1,.1,80.,180.),
            Transmission(102,None,0,(1,),6,.1,90.,190.),
            Transmission(103,None,2,(1,),11,.1,80.,260.),
        ]
        ch.transmissions=frames
        return [float(ch._evaluate(frame,1)[0]) for frame in frames[:3]]
    finally:config.CHANNEL_MODE=old
@wp.kernel
def kernel_two_phy_acks(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    r_n=d.n_radio
    s.now[e]=0
    s.state[e,0]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(1)
    s.dsdv_purge_due[e,0+2*r_n]=1
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,80,float(UAVNETSIM_TX_POWER_W))
    s.state[e,2]=wp.int8(ST_TX)
    s.next_hop[e,2]=wp.int8(1)
    s.dsdv_purge_due[e,2+2*r_n]=11
    s.direct_ack_end[e,0]=180
    s.direct_ack_dst[e,0]=wp.int8(1)
    s.dsdv_purge_due[e,0+3*r_n]=1
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,90,float(UAVNETSIM_TX_POWER_W))
    s.direct_ack_end[e,0+r_n]=190
    s.direct_ack_dst[e,0+r_n]=wp.int8(1)
    s.dsdv_purge_due[e,0+5*r_n]=6
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,180,float(UAVNETSIM_TX_POWER_W))
    ack0=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,1,100,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,1]=4.3429448190325175*wp.log(ack0)
    s.direct_ack_end[e,0]=NEVER_US
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,190,float(UAVNETSIM_TX_POWER_W))
    ack1=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,2,100,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,2]=4.3429448190325175*wp.log(ack1)
    s.direct_ack_end[e,0+r_n]=NEVER_US
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,260,float(UAVNETSIM_TX_POWER_W))
    s.state[e,2]=wp.int8(ST_IDLE)
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,300,float(UAVNETSIM_TX_POWER_W))
    main=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,0,300,float(UAVNETSIM_NOISE_W),s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,0]=4.3429448190325175*wp.log(main)
@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_two_source_direct_acks_simultaneously_with_main_data(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=3,grid_w=2,q_cap=8,device=device,routing_profile='dsdv',
                                     source_multichannel=True)
    xs=[100.,0.,10.,200.]
    gain0=(299792458./(2.4e9*4*math.pi))**2
    g=np.zeros((1,4,4),np.float32)
    for i in range(4):
        for j in range(4):
            if i!=j:g[0,i,j]=gain0/max(1,abs(xs[i]-xs[j]))**2
    net.set_channel_gain(g)
    out=wp.zeros((1,3),wp.float32,device=device)
    wp.launch(kernel_two_phy_acks,1,inputs=[net.state,net.dims,out],device=device)
    source=original_sinrs()
    result=out.numpy()[0]
    for k in range(3):
        assert float(result[k])==pytest.approx(source[k],abs=.004), (device,k,source,result)
    assert float(result[1])<6 and float(result[2])>6
