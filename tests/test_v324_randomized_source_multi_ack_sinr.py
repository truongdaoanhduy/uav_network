"""64 original-UavNetSim-vs-Warp randomized *per-frame* SINR timelines.

Replay the EXACT SAME randomized channel ID, independent PHY ACK frame
on/off decisions, and timeline into both implementations. This intentionally
does NOT claim Python MT19937 vs Warp SplitMix64 random-stream parity.
"""
from __future__ import annotations
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import simpy
import warp as wp

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import (
    NetworkBuffersV67, SimDimsV67, ST_TX, NEVER_US,
    UAVNETSIM_NOISE_W, UAVNETSIM_TX_POWER_W,
)
from zhang_xue.gpu.kernels.mac_v67 import (
    _source_overlap_energy_v319, _source_frame_sinr_v319,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/UavNetSim"))

from phy.channel import Channel, Transmission
from phy.a2a import path_gain
from utils import config


class _Node:
    def __init__(self, ident: int, x: float):
        self.identifier = ident
        self.coords = (x, 0., 50.)


class _Air:
    def has_line_of_sight(self, *args):
        return True


class _Bus:
    def publish(self, *args, **kwargs):
        pass


class _Metrics:
    def record_phy_result(self, *args):
        pass


class _Simulation:
    def __init__(self, env):
        self.env = env
        self.airspace = _Air()
        self.drones = [_Node(i, x) for i,x in enumerate((100.,0.,10.,200.))]
        self.event_bus = _Bus()
        self.metrics = _Metrics()


@wp.kernel
def _v324_replay_3_source_ack_frames(
    s: NetworkBuffersV67, dims: SimDimsV67,
    channel: wp.array2d(dtype=wp.int32),
    enabled: wp.array2d(dtype=wp.int32),
    out_db: wp.array2d(dtype=wp.float32),
):
    e = wp.tid()
    n = dims.n_radio
    noise = float(UAVNETSIM_NOISE_W)
    power = float(UAVNETSIM_TX_POWER_W)
    s.now[e] = 0
    s.state[e, 0] = wp.int8(ST_TX)
    s.next_hop[e, 0] = wp.int8(1)
    s.dsdv_purge_due[e, 0+2*n] = channel[e,0]
    for k in range(4):
        out_db[e,k]=-999.0
    # Main DATA: 0..300us.
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),dims,e,50,power)
    # Independent PHY ACK slot0 from radio2: 50..150us.
    if enabled[e,0] != 0:
        s.direct_ack_end[e,2] = 150
        s.direct_ack_dst[e,2] = wp.int8(1)
        s.dsdv_purge_due[e,2+3*n] = channel[e,1]
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),dims,e,100,power)
    # Independent PHY ACK slot1 from the SAME radio2: 100..250us.
    if enabled[e,1] != 0:
        s.direct_ack_end[e,2+n] = 250
        s.direct_ack_dst[e,2+n] = wp.int8(1)
        s.dsdv_purge_due[e,2+5*n] = channel[e,2]
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),dims,e,150,power)
    if enabled[e,0] != 0:
        sinr0=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,2,1,1,100,noise,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
        out_db[e,1]=4.3429448190325175*wp.log(sinr0)
        s.direct_ack_end[e,2]=NEVER_US
    # Third ACK from node3: 150..300us.
    if enabled[e,2] != 0:
        s.direct_ack_end[e,3]=300
        s.direct_ack_dst[e,3]=wp.int8(1)
        s.dsdv_purge_due[e,3+3*n]=channel[e,3]
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),dims,e,250,power)
    if enabled[e,1] != 0:
        sinr1=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,2,1,2,150,noise,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
        out_db[e,2]=4.3429448190325175*wp.log(sinr1)
        s.direct_ack_end[e,2+n]=NEVER_US
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),dims,e,300,power)
    if enabled[e,2] != 0:
        sinr2=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,3,1,1,150,noise,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
        out_db[e,3]=4.3429448190325175*wp.log(sinr2)
    main=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,dims,e,0,1,0,300,noise,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out_db[e,0]=4.3429448190325175*wp.log(main)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_64_random_source_vs_warp_multi_ack_sinr_timelines(device):
    if device=="cuda:0" and not wp.is_cuda_available():
        pytest.skip("GPU available again on the next test window")
    rng=np.random.default_rng(323)
    n=64
    channels=np.array([1,6,11],np.int32)[rng.integers(0,3,size=(n,4))]
    enabled=rng.integers(0,2,size=(n,3)).astype(np.int32)
    # Ensure corner coverage: all ACKs absent/present, same channel,
    # pairwise orthogonal channel, and two independent ACKs from node2.
    enabled[0]=[0,0,0]
    enabled[1]=[1,1,1]
    channels[1]=[1,1,1,1]
    enabled[2]=[1,1,1]
    channels[2]=[1,6,11,1]
    enabled[3]=[1,1,0]
    channels[3]=[11,6,6,11]

    net=WarpCompressedRadioNetworkV67(
        n,num_uavs=3,grid_w=2,q_cap=8,device=device,
        routing_profile="dsdv",source_multichannel=True,
    )
    points=[(x,0.,50.) for x in (100.,0.,10.,200.)]
    gains=np.zeros((n,4,4),np.float32)
    for i in range(4):
        for j in range(4):
            if i!=j:
                g=path_gain(math.dist(points[i],points[j]),
                            config.CARRIER_FREQUENCY,config.LOS_A2A_MODEL,True)
                gains[:,i,j]=np.float32(g)
    net.set_channel_gain(gains)
    actual_wp=wp.zeros((n,4),dtype=wp.float32,device=device)
    wp.launch(
        _v324_replay_3_source_ack_frames, dim=n,
        inputs=[net.state,net.dims,
                wp.array(channels,device=device),wp.array(enabled,device=device),actual_wp],
        device=device,
    )
    actual=actual_wp.numpy()

    saved_mode=config.CHANNEL_MODE
    config.CHANNEL_MODE="a2a"
    try:
        compared=0
        below=0
        above=0
        max_abs_error=0.0
        for e in range(n):
            env=simpy.Environment()
            ch=Channel(env,_Simulation(env))
            frames=[
                Transmission(1,None,0,(1,),int(channels[e,0]),.1,0.,300.),
            ]
            extras=[
                (2,int(channels[e,1]),50.,150.),
                (2,int(channels[e,2]),100.,250.),
                (3,int(channels[e,3]),150.,300.),
            ]
            for k,(tx,c,start,end) in enumerate(extras):
                if enabled[e,k]:
                    frames.append(Transmission(k+2,None,tx,(1,),c,.1,start,end))
            ch.transmissions=frames
            for frame in frames:
                slot=0 if frame.identifier==1 else frame.identifier-1
                expected=float(ch._evaluate(frame,1)[0])
                observed=float(actual[e,slot])
                diff=abs(expected-observed)
                max_abs_error=max(max_abs_error,diff)
                assert diff < .005,(e,slot,expected,observed,channels[e].tolist(),enabled[e].tolist())
                assert (observed >= 6.0)==(expected>=6.0)
                compared+=1
                below+=int(expected<6.0)
                above+=int(expected>=6.0)
        assert compared>=n*2
        assert below>0 and above>0
        assert max_abs_error<.005
    finally:
        config.CHANNEL_MODE=saved_mode
