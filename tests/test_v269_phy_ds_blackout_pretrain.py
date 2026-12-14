"""V269 pretraining checks: rooftop physics, node-level blackout, provenance idempotence."""
from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
from zhang_xue.gpu.network_view_v418_deliver_data_v67 import NV418_deliver_data_v67_0,NV418_deliver_data_v67_1,NV418_deliver_data_v67_2,NV418_deliver_data_v67_3
import math

import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.kernels.phy_v67 import G0_1M, compute_channel_gain_v67, compute_channel_gain_v67_np
from zhang_xue.gpu.kernels.roof_diffraction_v250 import knife_edge_db, roof_loss_rect_db
from zhang_xue.gpu.kernels.mac_v67 import _deliver_data_v67, _handle_hello_v67, _deliver_e2e_ack_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.state_v67 import NetworkBuffersV67, SimDimsV67
from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts

@wp.kernel
def _deliver_source_packet_v269(s:NetworkBuffersV67,dims:SimDimsV67,tx_node:int,app_origin:int,seq:int):
    _deliver_data_v67(NV418_deliver_data_v67_0(active_slot=s.active_slot,delivered_ptr=s.delivered_ptr,delivered_seq=s.delivered_seq,dsdv_delivered_bitmap=s.dsdv_delivered_bitmap,frozen=s.frozen,gcs_last_rx_us=s.gcs_last_rx_us,gcs_latest=s.gcs_latest,gcs_max_gain_v364=s.gcs_max_gain_v364,gcs_max_neg_hwm=s.gcs_max_neg_hwm,gcs_max_pos_hwm=s.gcs_max_pos_hwm,gcs_novel_evidence_v362=s.gcs_novel_evidence_v362,gcs_trigger_gen=s.gcs_trigger_gen,gcs_trigger_rx_us=s.gcs_trigger_rx_us,hello_rng=s.hello_rng,ledger_gen=s.ledger_gen,ledger_neg=s.ledger_neg,ledger_pos=s.ledger_pos,ledger_rx_age_s=s.ledger_rx_age_s),NV418_deliver_data_v67_1(mission_epoch_us=s.mission_epoch_us,next_pid=s.next_pid,now=s.now,overflow=s.overflow,pdr_cohort_v308_enabled=s.pdr_cohort_v308_enabled,pdr_expiry=s.pdr_expiry,pdr_expiry_v308=s.pdr_expiry_v308,pdr_gcs_received=s.pdr_gcs_received,pdr_invalid=s.pdr_invalid,pdr_offer_idx=s.pdr_offer_idx,pdr_seq=s.pdr_seq,pdr_seq_v308=s.pdr_seq_v308,peer_max_gain_v364=s.peer_max_gain_v364,peer_novel_evidence_v364=s.peer_novel_evidence_v364,pending_dst=s.pending_dst,pending_entries=s.pending_entries,pending_expiry=s.pending_expiry,pending_seq=s.pending_seq),NV418_deliver_data_v67_2(pending_valid=s.pending_valid,q_arrival=s.q_arrival,q_count=s.q_count,q_dst=s.q_dst,q_entries=s.q_entries,q_expiry=s.q_expiry,q_hops=s.q_hops,q_order=s.q_order,q_pid=s.q_pid,q_seq=s.q_seq,q_src=s.q_src,q_type=s.q_type,q_upstream_ttl=s.q_upstream_ttl,q_used=s.q_used,q_visited=s.q_visited,q_word0=s.q_word0,q_word1=s.q_word1,source_bench_delivered=s.source_bench_delivered),NV418_deliver_data_v67_3(source_bench_enabled=s.source_bench_enabled,state=s.state,stats_drop=s.stats_drop,stats_gcs=s.stats_gcs,stats_gcs_delivery_bits_v312=s.stats_gcs_delivery_bits_v312,stats_gcs_delivery_delay_us_v312=s.stats_gcs_delivery_delay_us_v312,stats_gcs_hops_v312=s.stats_gcs_hops_v312,stats_peer=s.stats_peer,tx_arrival_next=s.tx_arrival_next),dims,0,dims.gcs_id,tx_node,0,app_origin,seq)


def _set(net,key,idx,value):
    a=net.data[key].numpy()
    a[idx]=value
    wp.copy(net.data[key],wp.array(a,dtype=net.data[key].dtype,device=net.device))


def _put_packet(net,tx,origin,cell,gen,pos,neg,seq):
    assert not net.dims.scalable_wire
    _set(net,'q_word0',(0,tx,0,0),origin | (cell<<3) | (gen<<12))
    _set(net,'q_word1',(0,tx,0,0),pos | (neg<<16))
    _set(net,'q_entries',(0,tx,0),1)
    _set(net,'q_seq',(0,tx,0),seq)
    _set(net,'q_expiry',(0,tx,0),10_000_000)


def _deliver(net,tx,origin,seq,device):
    wp.launch(_deliver_source_packet_v269,dim=1,inputs=[net.state,net.dims,tx,origin,seq],device=device)


@pytest.mark.parametrize('v,expected',[(0.,6.0329),(-1.,0.),(1.,13.9257)])
def test_itu_p526_single_edge_approx(v,expected):
    assert knife_edge_db(v)==pytest.approx(expected,abs=.02)


def test_rooftop_dominant_obstacle_not_cumulative_and_height_sensitive():
    tx=[200.,500.,50.];rx=[800.,500.,50.]
    b1=(400.,500.,50.,-45.,110.)
    b2=(600.,500.,50.,-45.,110.)
    lo=roof_loss_rect_db(tx,rx,b1)
    hi=roof_loss_rect_db(tx,rx,b2)
    p=np.array([[tx,rx]],np.float32)
    g1=compute_channel_gain_v67_np(p,[b1],[],0,20,50.,obstacle_model='rooftop_knife_edge')[0,0,1]
    gm=compute_channel_gain_v67_np(p,[b1,b2],[],0,20,50.,obstacle_model='rooftop_knife_edge')[0,0,1]
    assert lo>25 and hi>25
    assert gm==pytest.approx(float(G0_1M/(600.**2)*10**(-max(lo,hi)/10)),rel=5e-6)
    assert gm<=g1
    high_tx=[200.,500.,140.];high_rx=[800.,500.,140.]
    assert roof_loss_rect_db(high_tx,high_rx,b1)==0.
    assert gm>0.


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_blackout_is_endpoint_outage_not_segment_intersection(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    # Blackout center=(525,525), R=100m; ray (370->680) intersects blackout,
    # but both endpoints are outside: not a line-blocking jammer model.
    p=np.array([[[370.,525.,50.],[680.,525.,50.],[525.,525.,50.]]],np.float32)
    bo=np.array([[10,10,100]],np.int32)
    buildings=np.empty((0,5),np.float32)
    alive=np.ones((1,3),np.uint8)
    ref=compute_channel_gain_v67_np(p,buildings,bo,0,20,50.,alive,
                                     blackout_shape='circle_m',obstacle_model='rooftop_knife_edge')
    assert ref[0,0,1]>0.
    assert np.all(ref[0,2,:]==0.) and np.all(ref[0,:,2]==0.)
    g=wp.zeros((1,3,3),dtype=wp.float32,device=device)
    wp.launch(compute_channel_gain_v67,(1,3),inputs=[
        wp.array(p,dtype=wp.float32,device=device),
        wp.array(alive,dtype=wp.uint8,device=device),
        wp.array(buildings,dtype=wp.float32,device=device),
        wp.array(bo,dtype=wp.int32,device=device),g,
        3,0,1,0,20,50.,3,12.,0,1,2],device=device)
    np.testing.assert_allclose(g.numpy(),ref,rtol=2e-5,atol=1e-13)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_duplicate_relay_stale_and_independent_origin_evidence(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device=device,aoi_ewma=True)
    assert net.dims.aoi_ewma == 1
    cid=17
    _put_packet(net,0,0,cid,4,3,1,100)
    _deliver(net,0,0,100,device)
    first=int(net.data['ledger_pos'].numpy()[0,6,0,cid])
    first_n=int(net.data['ledger_neg'].numpy()[0,6,0,cid])
    assert (first,first_n)==(3,1)
    assert int(net.data['stats_gcs'].numpy()[0])==1
    # Retransmission of exactly the same app source and seq cannot count again.
    _put_packet(net,1,0,cid,4,3,1,100)
    _deliver(net,1,0,100,device)
    assert (int(net.data['stats_gcs'].numpy()[0]),int(net.data['ledger_pos'].numpy()[0,6,0,cid]))==(1,3)
    # Same origin via a different relay with DIFFERENT packet seq but older count
    # must not replace newer generation (while it may count as packet rx).
    _put_packet(net,1,0,cid,3,1,0,101)
    _deliver(net,1,0,101,device)
    assert (int(net.data['ledger_pos'].numpy()[0,6,0,cid]),int(net.data['ledger_gen'].numpy()[0,6,0,cid]))==(3,4)
    # A different UAV is independent evidence, not a duplicate of UAV0.
    _put_packet(net,1,1,cid,5,2,0,202)
    _deliver(net,1,1,202,device)
    lp=net.data['ledger_pos'].numpy()[0,6,:,cid]
    ln=net.data['ledger_neg'].numpy()[0,6,:,cid]
    ts=net.data['ledger_gen'].numpy()[0,6,:,cid]
    assert lp[:2].tolist()==[3,2]
    mass=fuse_raw_provenance_counts(lp,ln,ts,mode='sum')
    expected=fuse_raw_provenance_counts([3,2],[1,0],[4,5],mode='sum')
    assert mass==pytest.approx(expected)
    # Compare with source-collapsing MAX: it must lose valid evidence from origin1.
    assert mass != pytest.approx(fuse_raw_provenance_counts(lp,ln,ts,mode='zhang_max'))
    _deliver(net,1,1,202,device)
    assert net.data['ledger_pos'].numpy()[0,6,:,cid].tolist()==lp.tolist()


def test_active_v267_science_semantics_do_not_silently_change():
    from zhang_xue.configuration.loader import load_scenario
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    c=load_scenario('research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
    p=GPUWorldV80Params.from_scenario(c,envs=1,device='cpu')
    assert (c.uav_alt_m,c.rect_building_height_m,c.fov_radius_m)==(50.,110.,50.)
    assert (c.num_targets,c.num_buildings,c.num_blackouts)==(40,20,7)
    assert (c.rf_obstacle_model,c.blackout_shape)==('rooftop_knife_edge','circle_m')
    assert (c.ds_fusion_mode,c.static_evidence_mode,c.ds_aoi_eta)==('sum','raw_u16_count',0.)
    assert p.static_raw_count is True and p.enable_data_mule is False
    assert c.enable_peer_dissemination is False

@wp.kernel
def _v269_hello_rx(s:NetworkBuffersV67,dims:SimDimsV67):
    _handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next),dims,0,0,1)


@wp.kernel
def _v269_ack_rx(s:NetworkBuffersV67,dims:SimDimsV67,src:int):
    _deliver_e2e_ack_v67(s.ack_origin_gen,s.delivered_ack_ptr,s.delivered_ack_seq,s.now,s.pending_dst,s.pending_entries,s.pending_expiry,s.pending_seq,s.pending_valid,s.pending_word0,s.stats_e2e,dims,0,0,src,1001)


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_v264_overlong_current_hello_route_fails_closed_without_torch(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,device=device)
    _set(net,'route_hop',(0,0,6),1)
    _set(net,'route_dist',(0,0,6),2)
    _set(net,'route_expiry',(0,0,6),10_000_000)
    _set(net,'hello_dv_hop',(0,1,6),2)
    _set(net,'hello_dv_dist',(0,1,6),6)
    _set(net,'hello_dv_mask',(0,1,6),(1<<1)|(1<<2))
    wp.launch(_v269_hello_rx,dim=1,inputs=[net.state,net.dims],device=device)
    assert int(net.data['route_hop'].numpy()[0,0,6])==-1
    assert int(net.data['route_expiry'].numpy()[0,0,6])==0


@pytest.mark.parametrize('device',['cpu','cuda:0'])
def test_v264_ack_wrong_destination_does_not_clear_pending_without_torch(device):
    if device!='cpu' and not wp.is_cuda_available():pytest.skip('CUDA unavailable')
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,device=device)
    _set(net,'pending_valid',(0,0,0),1)
    _set(net,'pending_seq',(0,0,0),1001)
    _set(net,'pending_dst',(0,0,0),6)
    _set(net,'pending_expiry',(0,0,0),int(net.data['now'].numpy()[0])+1_000_000)
    _set(net,'pending_entries',(0,0,0),1)
    _set(net,'pending_word0',(0,0,0,0),((12<<17)|(2<<5)) if net.dims.scalable_wire else ((12<<12)|(2<<3)))
    wp.launch(_v269_ack_rx,dim=1,inputs=[net.state,net.dims,2],device=device)
    assert int(net.data['pending_valid'].numpy()[0,0,0])==1
    assert int(net.data['ack_origin_gen'].numpy()[0,0,6,2])==-1
    wp.launch(_v269_ack_rx,dim=1,inputs=[net.state,net.dims,6],device=device)
    assert int(net.data['pending_valid'].numpy()[0,0,0])==0
    assert int(net.data['ack_origin_gen'].numpy()[0,0,6,2])==12


def test_active_raw_observation_encodes_553_with_masks_and_gcs_distance():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    torch=pytest.importorskip("torch")
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(
        'research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml',envs=2,device='cpu',seed=44))
    raw=torch.tensor(w.buffers['obs'].numpy())
    mask=torch.tensor(w.buffers['mask'].numpy())
    assert raw.shape==(2,6,549)
    actor=encode_actor_input_torch(raw,mask)
    assert actor.shape==(2,6,553)
    assert torch.equal(actor[...,-3:],mask.to(dtype=actor.dtype))
    assert torch.isfinite(actor).all()


def test_rooftop_does_not_use_legacy_per_building_loss_db_knob():
    # Scientific contract: knob is only meaningful for multi_obstacle.
    # Silently tuning the 12dB scalar does NOT calibrate rooftop model.
    p=np.array([[[100.,500.,50.],[900.,500.,50.]]],np.float32)
    rect=np.array([[500.,500.,45.,-55.,110.]],np.float32)
    kw=dict(obstacle_model='rooftop_knife_edge')
    g12=compute_channel_gain_v67_np(p,rect,[],0,20,50.,per_building_loss_db=12.,**kw)
    g35=compute_channel_gain_v67_np(p,rect,[],0,20,50.,per_building_loss_db=35.,**kw)
    np.testing.assert_array_equal(g12,g35)
    a12=compute_channel_gain_v67_np(p,rect,[],0,20,50.,per_building_loss_db=12.,obstacle_model='multi_obstacle')
    a35=compute_channel_gain_v67_np(p,rect,[],0,20,50.,per_building_loss_db=35.,obstacle_model='multi_obstacle')
    assert a12[0,0,1]>a35[0,0,1]


def test_gcs_and_uav_spawns_outside_blackout_but_targets_may_be_inside():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    cfg='research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml'
    n=64
    w=WarpParallelMissionV80(GPUWorldV80Params.from_yaml(cfg,envs=n,device='cpu',seed=44))
    bo=w.blackout_wp.numpy().reshape(n,7,3)
    centers=(bo[:,:,:2].astype(np.float64)+.5)*50.
    radius=bo[:,:,2].astype(np.float64)
    spawns=w.buffers['positions'].numpy()[:,:6,:2]
    gcs_in=np.linalg.norm(centers,axis=-1)<=radius
    spawn_in=(np.linalg.norm(spawns[:,:,None,:]-centers[:,None,:,:],axis=-1)<=radius[:,None,:])
    assert not gcs_in.any() and not spawn_in.any()
    true=w.buffers['truth'].numpy()
    cell_centers=np.array([[((cid%20)+.5)*50.,((cid//20)+.5)*50.] for cid in range(400)])
    targets_in=0
    for e in range(n):
        locs=cell_centers[np.flatnonzero(true[e])]
        targets_in+=int(np.any(np.linalg.norm(locs[:,None,:]-centers[e,None,:,:],axis=-1)<=radius[e,None,:],axis=1).sum())
    assert targets_in>0, 'Target-in-blackout is permitted; do not silently exclude'
