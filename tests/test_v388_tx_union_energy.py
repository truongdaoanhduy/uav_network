"""Additive PA airtime differs from the physical union blocking receive."""
from zhang_xue.gpu.network_view_v418_start_v67 import NV418_start_v67_0,NV418_start_v67_1,NV418_start_v67_2,NV418_start_v67_3
from zhang_xue.gpu.network_view_v411_source_overlap_energy_v384 import NV411_source_overlap_energy_v384_0,NV411_source_overlap_energy_v384_1,NV411_source_overlap_energy_v384_2
import pytest
import warp as wp
import torch
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,ST_TX,ST_IDLE,NEVER_US
from zhang_xue.gpu.kernels.source_overlap_v383 import _source_overlap_energy_v384
from zhang_xue.gpu.kernels.radio_energy_v383 import debit_actual_radio_v383

@wp.kernel
def overlap(s:NetworkBuffersV67,d:SimDimsV67):
    s.state[0,0]=wp.int8(ST_TX);s.next_hop[0,0]=wp.int8(1)
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,80,.1,1.e-9)
    s.direct_ack_end[0,0]=180
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,120,.1,1.e-9)
    s.direct_ack_end[0,d.n_radio]=220
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,180,.1,1.e-9)
    s.direct_ack_end[0,0]=NEVER_US
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,220,.1,1.e-9)
    s.direct_ack_end[0,d.n_radio]=NEVER_US
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,300,.1,1.e-9)
    s.state[0,0]=wp.int8(ST_IDLE)
    _source_overlap_energy_v384(NV411_source_overlap_energy_v384_0(active_slot=s.active_slot,direct_ack_dst=s.direct_ack_dst,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,gain=s.gain,hello_pending=s.hello_pending,next_hop=s.next_hop,now=s.now,q_arrival=s.q_arrival,q_count=s.q_count),NV411_source_overlap_energy_v384_1(q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_type=s.q_type,q_used=s.q_used,radio_alive=s.radio_alive,radio_in_blackout_v396=s.radio_in_blackout_v396,retries=s.retries,route_expiry=s.route_expiry,route_hop=s.route_hop,rx_decoded_airtime_us=s.rx_decoded_airtime_us,rx_interf_energy=s.rx_interf_energy,rx_interf_last_us=s.rx_interf_last_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,state=s.state),NV411_source_overlap_energy_v384_2(tx_union_airtime_us_v388=s.tx_union_airtime_us_v388,overflow=s.overflow),d,0,1000000,.1,1.e-9)
    s.tx_airtime[0,0]=500;s.data_tx_airtime_us[0,0]=300


def test_main_and_two_ack_overlaps_charge_idle_using_union_not_additive_tx():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    n,b=w.network.data,w.buffers
    n['gain'].zero_();n['state'].fill_(ST_IDLE);n['direct_ack_end'].fill_(NEVER_US)
    n['rx_interf_last_us'].zero_();n['now'].zero_()
    for key in ('tx_airtime','data_tx_airtime_us','hello_tx_airtime_us','rx_decoded_airtime_us',
                'hello_extra_energy_j','data_extra_energy_j'):n[key].zero_()
    if 'tx_union_airtime_us_v388' in n:n['tx_union_airtime_us_v388'].zero_()
    b['battery'].fill_(1000.);b['battery_comp'].zero_()
    wp.launch(overlap,1,inputs=[w.network.state,w.network.dims],device='cpu')
    wp.launch(debit_actual_radio_v383,(1,6),inputs=[w.network.state,w.network.dims,b['battery'],
        b['battery_comp'],b['step_blocked'],b['step_radio_energy_j'],1.,1.,.2,.25],device='cpu')
    expected_idle=.2*(1.-300.e-6)
    assert n['radio_listen_energy_j'].numpy()[0,0]==pytest.approx(expected_idle,abs=2e-8)
    # One physical PA must pay static bias over union, not sum of overlapping streams.
    assert b['step_radio_energy_j'].numpy()[0,0]==pytest.approx(.0004+expected_idle,abs=2e-8)
    assert n['tx_union_airtime_us_v388'].numpy()[0,0]==300
    assert n['tx_airtime'].numpy()[0,0]==500
    funded=torch.zeros((1,6),dtype=torch.bool);funded[0,0]=True
    assert float(funded_idle_baseline_v386(w,funded,.2)[0])==pytest.approx(expected_idle,abs=2e-8)

from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _start_v67
import numpy as np

@wp.kernel
def start_real_hello(s:NetworkBuffersV67,d:SimDimsV67):
    _start_v67(NV418_start_v67_0(ack_power_setting_v392=s.ack_power_setting_v392,active_slot=s.active_slot,backoff_rem=s.backoff_rem,data_power_setting=s.data_power_setting,deadline=s.deadline,direct_ack_end=s.direct_ack_end,direct_ack_power_v392=s.direct_ack_power_v392,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_purge_due=s.dsdv_purge_due,frame_tx_power=s.frame_tx_power,frozen=s.frozen,gain=s.gain,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_offer_pose=s.hello_offer_pose),NV418_start_v67_1(hello_pending=s.hello_pending,hello_power_setting=s.hello_power_setting,next_hop=s.next_hop,now=s.now,overflow=s.overflow,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_expiry=s.q_expiry,q_order=s.q_order,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,radio_alive=s.radio_alive,retries=s.retries,route_expiry=s.route_expiry),NV418_start_v67_2(route_hop=s.route_hop,route_xyz=s.route_xyz,rx_corrupt=s.rx_corrupt,rx_interf=s.rx_interf,rx_interf_energy=s.rx_interf_energy,rx_interf_inst=s.rx_interf_inst,rx_interf_last_us=s.rx_interf_last_us,rx_lock=s.rx_lock,rx_lock_direct_ack=s.rx_lock_direct_ack,rx_lock_dur_us=s.rx_lock_dur_us,rx_rf_exposure_v383=s.rx_rf_exposure_v383,rx_sig=s.rx_sig,rx_sig_energy=s.rx_sig_energy,source_attempt_count=s.source_attempt_count,source_attempt_expiry=s.source_attempt_expiry,source_attempt_key=s.source_attempt_key,source_listen_poll_due=s.source_listen_poll_due,state=s.state),NV418_start_v67_3(stats_retransmit_started_v393=s.stats_retransmit_started_v393,tx_pkt_id=s.tx_pkt_id,tx_power_current=s.tx_power_current),d,0,0,328,-1,0,1,.1,1.e-9,1.e-12,4.,wp.uint32(1))

@pytest.mark.parametrize('cumulative',[False,True])
def test_cross_window_tx_union_has_exact_reset_and_slice_accumulation(cumulative):
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',routing_profile='neighbor82',
        neighbor82_v377=True,enable_peer_telemetry=True)
    n.data['hello_due'].fill_(NEVER_US)
    wp.launch(start_real_hello,1,inputs=[n.state,n.dims],device='cpu')
    failed=wp.zeros(1,dtype=wp.uint8,device='cpu');budget=wp.zeros(1,dtype=wp.int32,device='cpu')
    found=[]
    for i,dt in enumerate((100,100,200)):
        n.step(duration_us=dt,failed=failed,clear_accumulators=(not cumulative or i==0),event_budget_baseline=budget)
        found.append(int(n.data['tx_union_airtime_us_v388'].numpy()[0,0]))
    assert found==([100,200,328] if cumulative else [100,100,128])


def test_tx_union_obeys_selective_episode_reset():
    n=WarpCompressedRadioNetworkV67(2,num_uavs=2,grid_w=2,device='cpu',routing_profile='dsdv')
    n.data['tx_union_airtime_us_v388'].fill_(17)
    n.reset(np.array([True,False]))
    assert n.data['tx_union_airtime_us_v388'].numpy()[0].tolist()==[0,0,0]
    assert n.data['tx_union_airtime_us_v388'].numpy()[1].tolist()==[17,17,17]
