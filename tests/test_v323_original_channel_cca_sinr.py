"""V323 differential UavNetSim SOURCE Channel._evaluate/is_busy_for vs NVIDIA Warp.

Original upstream code imported unchanged. Tests all non-overlapping 1,6,11
and co-channel CCA/SINR, not just numerical thresholds.
"""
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
    _source_overlap_energy_v319(s,d,e,200,float(UAVNETSIM_TX_POWER_W))
    ratio=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,1,0,200,float(UAVNETSIM_NOISE_W))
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

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('ch_a,ch_b',[(1,1),(1,6),(1,11),(6,1),(6,6),(6,11),(11,1),(11,6),(11,11)])
def test_original_source_multichannel_cca_sinr(device,ch_a,ch_b):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('No CUDA')
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,q_cap=8,device=device,
                    routing_profile='dsdv',source_multichannel=True)
    d=np.zeros((1,3,3),np.float32)
    xs=(100.,0.,10.)
    gain0=(299792458.0/(2.4e9*4*math.pi))**2
    for i in range(3):
        for j in range(3):
            if i!=j:d[0,i,j]=gain0/max(1.,abs(xs[i]-xs[j]))**2
    n.set_channel_gain(d)
    out=wp.zeros((1,2),dtype=wp.float32,device=device)
    wp.launch(exercise_source_multichannel,dim=1,inputs=[n.state,n.dims,ch_a,ch_b,out],device=device)
    actual=out.numpy()[0]
    expected_sinr,expected_busy=source_result(ch_a,ch_b)
    assert float(actual[0])==pytest.approx(float(expected_sinr),abs=.003)
    assert bool(round(float(actual[1])))==expected_busy
