"""G04: CCA must sense the physical channel of the NEXT FIFO-selected frame.

Source DSDV places HELLO and DATA in one ordered MAC admission queue. When
DATA came first and a HELLO is also pending, CCA for that DATA must NOT sense
the later HELLO channel. Test this at the actual Warp _busy_v67 function.
"""
from zhang_xue.gpu.network_view_v418_source_overlap_energy_v319 import NV418_source_overlap_energy_v319_0,NV418_source_overlap_energy_v319_1
from zhang_xue.gpu.network_view_v411_busy_v67 import NV411_busy_v67_0,NV411_busy_v67_1
import pytest
import warp as wp
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,DSDV_CTRL_CAP,NEVER_US
from zhang_xue.gpu.kernels.mac_v67 import _busy_v67, _source_overlap_energy_v319, _source_frame_sinr_v319


@wp.kernel
def probe_v352_fifo_cca(s:NetworkBuffersV67,d:SimDimsV67,
                        hello_first:int, ack_priority:int, packet_state:int,
                        out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    # UAV0 has two MAC candidates: HELLO in channel 1, DATA in channel 11.
    # UAV1 is already on the air on channel 1 with 500mW.
    s.now[e]=100
    s.hello_pending[e,0]=wp.uint8(1)
    s.dsdv_ctrl_count[e,0]=wp.uint8(1)
    s.dsdv_ctrl_head[e,0]=wp.uint8(0)
    s.dsdv_ctrl_ids[e,0,DSDV_CTRL_CAP]=1
    s.dsdv_ctrl_arrival[e,0,0]=5 if hello_first!=0 else 10
    s.q_count[e,0]=wp.uint8(1)
    s.q_used[e,0,0]=wp.uint8(1)
    s.q_order[e,0,0]=wp.uint8(0)
    s.q_arrival[e,0,0]=8 if hello_first!=0 else 5
    s.q_type[e,0,0]=wp.uint8(1 if ack_priority!=0 else 0)
    s.q_dst[e,0,0]=wp.int8(2)
    s.q_expiry[e,0,0]=NEVER_US
    s.q_expiry[e,0,0+d.q_cap]=500 if packet_state==2 else 0
    s.q_expiry[e,0,0+2*d.q_cap]=11
    s.route_hop[e,0,2]=wp.int8(-1 if packet_state==1 else 2)
    s.route_expiry[e,0,2]=NEVER_US
    s.state[e,1]=wp.int8(ST_TX)
    s.frame_tx_power[e,1]=.5
    s.dsdv_purge_due[e,1+2*d.n_radio]=1
    s.gain[e,1,0]=5.e-10
    # Sensitivity for channel 1: 500mW*5e-10=2.5e-10W > CCA threshold.
    # For channel 11: channel 1 does NOT overlap (|11-1|=10 >=5).
    out[e]=_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,0,.1,6.30957344e-12)


@pytest.mark.parametrize('hello_first,ack_priority,packet_state,expected_busy',[
    (False,False,0,0), # Older DATA on channel11, interferer on HELLO channel1
    (True,False,0,1),  # Older HELLO on channel1 genuinely sees other TX
    (False,True,0,0),  # Earlier E2E ACK uses its own channel11
    (False,False,1,1), # DATA route missing: only HELLO is eligible
    (False,False,2,1), # DATA in DSDV waiting list: only HELLO is eligible
])
def test_source_fifo_cca_matches_frame_channel(hello_first,ack_priority,packet_state,expected_busy):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='dsdv',source_multichannel=True,q_cap=8,
        overlap_weighted_sinr_optin=True)
    net.dims.hello_power_control=1
    out=wp.zeros(1,dtype=wp.int32,device='cpu')
    wp.launch(probe_v352_fifo_cca,dim=1,
              inputs=[net.state,net.dims,int(hello_first),int(ack_priority),packet_state,out],device='cpu')
    assert int(out.numpy()[0])==expected_busy


@wp.kernel
def probe_v352_variable_frame_sinr(s:NetworkBuffersV67,d:SimDimsV67,
                                  desired_p:float,interferer_p:float,
                                  interferer_ch:int,is_interferer_hello:int,
                                  out:wp.array2d(dtype=wp.float32)):
    e=wp.tid()
    n=d.n_radio
    s.now[e]=0
    s.rx_interf_last_us[e,0]=0
    s.state[e,0]=wp.int8(ST_TX)
    s.state[e,1]=wp.int8(ST_TX)
    s.next_hop[e,0]=wp.int8(2)
    s.next_hop[e,1]=wp.int8(-1 if is_interferer_hello!=0 else 2)
    s.frame_tx_power[e,0]=desired_p
    s.frame_tx_power[e,1]=interferer_p
    s.gain[e,0,2]=8.e-11
    s.gain[e,1,2]=5.e-11
    s.dsdv_purge_due[e,0+2*n]=1
    s.dsdv_purge_due[e,1+2*n]=interferer_ch
    _source_overlap_energy_v319(NV418_source_overlap_energy_v319_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV418_source_overlap_energy_v319_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state,tx_union_airtime_us_v388=s.tx_union_airtime_us_v388),d,e,100,.1)
    idx=n+2*0*n+2
    out[e,0]=s.rx_interf_energy[e,idx]
    out[e,1]=_source_frame_sinr_v319(s.radio_alive,s.rx_interf_energy,s.rx_rf_exposure_v383,d,e,0,2,0,100,4.3895770929e-13,s.gain,s.frame_tx_power,s.direct_ack_power_v392,s.state,s.tx_power_current[e])
    out[e,2]=float(_busy_v67(NV411_busy_v67_0(active_slot=s.active_slot,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry),NV411_busy_v67_1(q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,state=s.state),d,e,2,.1,6.30957344e-12))


@pytest.mark.parametrize('desired_p,other_p,other_ch,is_hello',[
    (.025,.025,1,False),
    (.025,.5,1,False),
    (.025,.5,11,False),
    (.5,.025,1,True),
    (.5,.5,11,True),
])
def test_phy_signal_and_interference_use_each_latched_frame_power(
    desired_p,other_p,other_ch,is_hello):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
        routing_profile='dsdv',source_multichannel=True,q_cap=8,
        overlap_weighted_sinr_optin=True)
    net.dims.hello_power_control=1
    net.dims.data_power_control=1
    out=wp.zeros((1,3),dtype=wp.float32,device='cpu')
    wp.launch(probe_v352_variable_frame_sinr,dim=1,
        inputs=[net.state,net.dims,desired_p,other_p,other_ch,int(is_hello),out],
        device='cpu')
    interference=other_p*5e-11 if other_ch==1 else 0.
    desired=desired_p*8e-11
    expected_sinr=desired/(4.3895770929e-13+interference)
    expected_cca=bool(desired+interference>=6.30957344e-12)
    actual=out.numpy()[0]
    assert float(actual[0])==pytest.approx(interference*100,rel=5e-6,abs=1e-19)
    assert float(actual[1])==pytest.approx(expected_sinr,rel=5e-6)
    assert bool(int(actual[2]))==expected_cca
