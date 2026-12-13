"""128 independent original-UavNetSim CCA probes versus Warp CPU/CUDA.

Replays the same packet channel choices and frame activeness; tests LoS/NLoS,
multiple source PHY ACKs, near/far nodes and summed channel-filtered energy.
Warp SplitMix64 and Python Random sequences are intentionally NOT compared.
"""
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
from pathlib import Path
import math
import sys

import numpy as np
import pytest
import simpy
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,NEVER_US,UAVNETSIM_CCA_W,UAVNETSIM_TX_POWER_W
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'third_party/UavNetSim'))
from phy.channel import Channel,Transmission
from phy.a2a import path_gain
from utils import config

class _Node:
    def __init__(self,i,x):
        self.identifier=i;self.coords=(float(x),0.,50.)
class _Air:
    def __init__(self,los):
        self.los=los
    def has_line_of_sight(self,a,b):
        return self.los.get(float(a[0]),True)
class _Bus:
    def publish(self,*a,**k):pass
class _Metric:
    def record_phy_result(self,*a):pass
class _Sim:
    def __init__(self,env,xs,los):
        self.env=env
        self.airspace=_Air({float(x):l for x,l in zip(xs,los)})
        self.drones=[_Node(i,x) for i,x in enumerate(xs)]
        self.event_bus=_Bus();self.metrics=_Metric()

@wp.kernel
def _channel_cca_probe_128(s:NetworkBuffersV67,d:SimDimsV67,
        choices:wp.array2d(dtype=wp.int32),enabled:wp.array2d(dtype=wp.int32),
        output:wp.array(dtype=wp.int32)):
    e=wp.tid()
    n=d.n_radio
    s.now[e]=100
    s.q_count[e,1]=wp.uint8(1)
    s.q_used[e,1,0]=wp.uint8(1)
    s.q_order[e,1,0]=wp.uint8(0)
    # The source comparison requires a routable synthetic destination 0.
    s.q_dst[e,1,0]=wp.int8(0)
    # Include a valid next-hop and expiry; otherwise _busy_v67 correctly
    # refuses to select the synthetic packet, defaulting to channel 1.
    s.q_expiry[e,1,0]=wp.int32(200)
    s.route_hop[e,1,0]=wp.int8(0)
    s.route_expiry[e,1,0]=wp.int32(200)
    s.q_expiry[e,1,2*d.q_cap]=choices[e,0]
    if enabled[e,0]!=0:
        s.state[e,0]=wp.int8(ST_TX)
        s.dsdv_purge_due[e,0+2*n]=choices[e,1]
    if enabled[e,1]!=0:
        s.direct_ack_end[e,2]=150
        s.dsdv_purge_due[e,2+3*n]=choices[e,2]
    if enabled[e,2]!=0:
        s.direct_ack_end[e,2+n]=150
        s.dsdv_purge_due[e,2+5*n]=choices[e,3]
    if enabled[e,3]!=0:
        s.state[e,3]=wp.int8(ST_TX)
        s.dsdv_purge_due[e,3+2*n]=choices[e,4]
    output[e]=_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,1,float(UAVNETSIM_TX_POWER_W),float(UAVNETSIM_CCA_W))


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_128_random_original_channel_busy_vs_warp(device):
    if device=='cuda:0' and not wp.is_cuda_available():pytest.skip('CUDA available after GPU restoration')
    n=128;rng=np.random.default_rng(324)
    channel=np.array([1,6,11],np.int32)[rng.integers(0,3,(n,5))]
    enabled=rng.integers(0,2,(n,4),dtype=np.int32)
    xs=np.zeros((n,4),np.float32)
    xs[:,0]=rng.integers(150,600,n)
    xs[:,1]=0
    xs[:,2]=rng.integers(10,100,n)
    xs[:,3]=rng.integers(650,1100,n)
    los=rng.integers(0,2,(n,4),dtype=np.int32).astype(bool)
    los[:,1]=True
    # Include controlled extremes plus random near/far NLoS.
    enabled[0]=[0,0,0,0]
    enabled[1]=[1,1,1,1];channel[1]=[1,1,1,1,1]
    enabled[2]=[1,1,1,1];channel[2]=[1,6,11,6,11]
    gains=np.zeros((n,4,4),np.float32)
    for e in range(n):
        coords=[(float(xs[e,i]),0.,50.) for i in range(4)]
        for i in range(4):
            for j in range(4):
                if i!=j:
                    model=config.LOS_A2A_MODEL if los[e,i] else config.NLOS_A2A_MODEL
                    gains[e,i,j]=np.float32(path_gain(math.dist(coords[i],coords[j]),
                        config.CARRIER_FREQUENCY,model,bool(los[e,i])))
    net=WarpCompressedRadioNetworkV67(n,num_uavs=3,grid_w=2,q_cap=8,device=device,
                                     routing_profile='dsdv',source_multichannel=True)
    net.set_channel_gain(gains)
    out=wp.zeros(n,wp.int32,device=device)
    wp.launch(_channel_cca_probe_128,dim=n,inputs=[net.state,net.dims,
              wp.array(channel,device=device),wp.array(enabled,device=device),out],
              device=device)
    actual=out.numpy().astype(bool)
    prev=config.CHANNEL_MODE
    config.CHANNEL_MODE='a2a'
    try:
        expected=[]
        for e in range(n):
            env=simpy.Environment();env.run(until=100)
            sim=_Sim(env,xs[e],los[e])
            reference=Channel(env,sim)
            trans=[]
            source=[(0,1),(2,2),(2,3),(3,4)]
            for k,(tx,cidx) in enumerate(source):
                if enabled[e,k]:
                    trans.append(Transmission(k+1,None,tx,(1,),int(channel[e,cidx]),
                                             .1,50.,150.))
            reference.transmissions=trans
            expected.append(bool(reference.is_busy_for(sim.drones[1],int(channel[e,0]))))
    finally:
        config.CHANNEL_MODE=prev
    assert 10 < sum(expected) < n-10
    np.testing.assert_array_equal(actual,np.array(expected,dtype=bool))
