"""V394 D3: desired signal at decode; interference keeps gain-weighted overlap."""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67, ST_TX, ST_IDLE
from zhang_xue.gpu.kernels.mac_v67 import _source_overlap_energy_v319, _source_frame_sinr_v319

@wp.kernel
def overlap_then_gain_refresh(s: NetworkBuffersV67, d: SimDimsV67, old: float,
                              out: wp.array(dtype=wp.float32)):
    e=wp.tid()
    s.state[e,0]=wp.int8(ST_TX)
    s.state[e,1]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(2)
    s.next_hop[e,1]=wp.int8(2)
    s.frame_tx_power[e,0]=0.1
    s.frame_tx_power[e,1]=0.2
    s.gain[e,0,2]=0.001
    s.gain[e,1,2]=old
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,50,0.1)
    s.state[e,1]=wp.int8(ST_IDLE)
    s.gain[e,0,2]=0.002
    s.gain[e,1,2]=0.004
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,100,0.1)
    out[e]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,2,0,100,0.00001,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])

@pytest.mark.parametrize('old_gain',[0.0,0.001,0.01])
def test_integrated_gain_preserves_completed_interference_without_retroactive_reweight(old_gain):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    out=wp.zeros(1,dtype=wp.float32,device='cpu')
    wp.launch(overlap_then_gain_refresh,dim=1,inputs=[n.state,n.dims,old_gain,out],device='cpu')
    expected=(0.1*0.002)/(0.00001+0.2*old_gain*0.5)
    assert out.numpy()[0]==pytest.approx(expected,rel=2e-6)

def test_expected_ratio_matches_unmodified_pinned_channel(monkeypatch):
    from pathlib import Path
    import sys, math
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/UavNetSim'))
    from phy.channel import Channel, Transmission
    from utils import config
    monkeypatch.setattr(config,'noise_power_watt',lambda:0.00001)
    c=Channel.__new__(Channel)
    c.env=SimpleNamespace(now=100)
    target=Transmission(1,None,0,(2,),1,0.1,0.0,100.0)
    c.transmissions=[target,Transmission(2,None,1,(2,),1,0.2,0.0,50.0)]
    observed_times=[]
    def estimates(ids,rx):
        observed_times.append(c.env.now)
        return {(tx,rx):SimpleNamespace(lower=g,upper=g,nominal=g)
                for tx,g in [(0,0.002),(1,0.004)]}
    c._estimates=estimates
    expected=(0.1*0.002)/(0.00001+0.2*0.004*0.5)
    assert c._evaluate(target,2)[0]==pytest.approx(10*math.log10(expected))
    assert observed_times==[100]
