"""V394 domain-2 CPU evidence tests, based on the original 21-item D2 audit."""
import math
import numpy as np
import pytest
import warp as wp


def test_d2_01_zhang_max_xue_aoi_legal_and_unsafe_combinations_rejected():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    legal=GPUWorldV80Params(static_raw_count=True,zhang_max_fusion_v364=True,ds_aoi_eta=0.02)
    legal.validate()
    with pytest.raises(ValueError,match='static_raw_count'):
        GPUWorldV80Params(static_raw_count=False,zhang_max_fusion_v364=True,ds_aoi_eta=0.02).validate()
    with pytest.raises(ValueError,match='UQ8.8'):
        GPUWorldV80Params(static_raw_count=False,zhang_max_fusion_v364=False,ds_aoi_eta=0.0).validate()


def test_d2_09_local_ds_snapshot_not_aliased():
    import torch
    from tests.test_v287_zhang_eq26_footprint import _world
    world=_world('cpu',envs=1)
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    prior=local_ds_from_world_v280(world,learner_device='cpu')
    old=prior.clone()
    pos=wp.to_torch(world.buffers['positions'])
    x,y=(int(v//50) for v in pos[0,0,:2].tolist())
    cid=y*20+x
    wp.to_torch(world.network.state.ledger_pos)[0,0,0,cid]=5
    wp.to_torch(world.network.state.ledger_gen)[0,0,0,cid]=0
    later=local_ds_from_world_v280(world,learner_device='cpu')
    assert not torch.equal(later,old)
    torch.testing.assert_close(prior,old,atol=0,rtol=0)


def test_d2_09_footprint_snapshot_not_aliased():
    import torch
    from tests.test_v287_zhang_eq26_footprint import _world
    from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
    w=_world('cpu',envs=1)
    pos=wp.to_torch(w.buffers['positions']); b=wp.to_torch(w.build_wp)
    b[:,:2]=-1000.
    b[0,:4]=torch.tensor([200.,200.,40.,-50.])
    pos[0,0,:2]=torch.tensor([110.,200.])
    prior=eq26_footprint_from_world_v287(w,learner_device='cpu')
    old=prior.clone()
    pos[0,0,:2]=torch.tensor([700.,700.])
    later=eq26_footprint_from_world_v287(w,learner_device='cpu')
    assert not torch.equal(later,old)
    torch.testing.assert_close(prior,old,atol=0,rtol=0)

from zhang_xue.gpu.kernels.mission_v79_kernels import _fuse_uq88_v364
from zhang_xue.gpu.state_v67 import NetworkBuffersV67

@wp.kernel
def _probe_d2_fuse(net:NetworkBuffersV67,output:wp.array(dtype=wp.float32),
                   receiver:int, cell:int,t:int,eta:float,raw:int,max_mode:int):
    m=_fuse_uq88_v364(net,0,receiver,cell,t,wp.float64(-1.6094379124341),wp.float64(-1.6094379124341),eta,raw,max_mode)
    output[0]=m[0];output[1]=m[1];output[2]=m[2]


def test_d2_02_xue_mass_discount_once_no_post_upload_decay():
    import torch
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cpu',aoi_ewma=False)
    gen=wp.to_torch(net.state.ledger_gen);counts=wp.to_torch(net.state.ledger_pos)
    ages=wp.to_torch(net.state.ledger_rx_age_s)
    gen[0,6,0,7]=1;counts[0,6,0,7]=1;ages[0,6,0,7]=math.log(2)/0.02
    out=wp.zeros(3,dtype=wp.float32,device='cpu')
    wp.launch(_probe_d2_fuse,1,inputs=[net.state,out,6,7,40,0.02,1,1],device='cpu')
    got=out.numpy()
    assert float(got[0])==pytest.approx(0.40,abs=0.002),got
    wp.launch(_probe_d2_fuse,1,inputs=[net.state,out,6,7,400,0.02,1,1],device='cpu')
    np.testing.assert_allclose(out.numpy(),got,atol=1e-6,rtol=0)


def test_d2_05_raw_counts_initialize_network_monotonic_mac():
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
    p=GPUWorldV80Params(envs=1,device='cpu',seed=44,static_raw_count=True,ds_aoi_eta=0.02)
    w=WarpParallelMissionV80(p)
    assert int(w.network.dims.aoi_ewma)==0


def test_d2_15_default_threshold_matches_zhang_without_uncertainty_ceiling():
    from zhang_xue.gpu.mission_v79 import GPUWorldV79Params
    p=GPUWorldV79Params()
    assert p.confirm_th==pytest.approx(.95)
    assert p.ds_uncertainty_ceiling==pytest.approx(1.)


def test_d2_20_local_ds_halfopen_boundary_unknown():
    import torch
    from tests.test_v287_zhang_eq26_footprint import _world
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    w=_world('cpu',envs=1)
    p=wp.to_torch(w.buffers['positions'])
    p[0,0,:2]=torch.tensor([1000.,500.])
    g=local_ds_from_world_v280(w,learner_device='cpu')
    assert g[0,0].tolist()==pytest.approx([0.,1.])


def _world_v288_d2():
    from pathlib import Path
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
    from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
    cfg=Path('research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml')
    p=GPUWorldV80Params.from_yaml(cfg,envs=1,device='cpu',seed=44,
        zhang_force_action=True,zhang_reward_no_shield=True,
        emit_pooled_observation=False,r_tp=0.0,
        scenario_overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance'])
    return WarpParallelMissionV288(p)


def test_d2_03_07_blackout_c3_requires_gcs_truth_once_no_duplicate_reward():
    import torch
    from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288
    w=_world_v288_d2()
    assert w.params.enforce_xue_blackout_c3_v395
    assert w.params.zhang_require_truth_v395
    assert w.params.zhang_once_per_cell_v387
    cid=37
    wp.to_torch(w.buffers['truth']).zero_()
    wp.to_torch(w.buffers['truth'])[0,cid]=1
    p=wp.to_torch(w.network.state.ledger_pos)
    g=wp.to_torch(w.network.state.ledger_gen)
    p[0,0,0,cid]=10;g[0,0,0,cid]=1
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==0
    p[0,6,0,cid]=10;g[0,6,0,cid]=1
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==1
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==0
    # High-confidence false alarm must not receive discovery bonus.
    g[0,6,1,cid+1]=1;p[0,6,1,cid+1]=20
    apply_zhang_reward_v288(w)
    assert int(w.buffers['v288_discoveries'].numpy()[0])==0


def test_d2_10_blackout_counter_reset_and_norm():
    import torch
    from tests.test_v287_zhang_eq26_footprint import _world
    from zhang_xue.gpu.kernels.blackout_aoi_v395 import update_blackout_aoi_v395
    w=_world('cpu',envs=1)
    theta=w.buffers['blackout_aoi_steps']
    norm=w.buffers['blackout_staleness_norm']
    pos=wp.to_torch(w.buffers['positions']); battery=wp.to_torch(w.buffers['battery'])
    battery[0,0]=10000.
    bo=wp.to_torch(w.blackout_wp)
    if len(bo)>0:
        bo[:]=0
    pos[0,0,:2]=torch.tensor([25.,25.])
    for _ in range(5):
        w._launch(update_blackout_aoi_v395,(1,6),[
            w.buffers['positions'],theta,norm,
            w.buffers['battery'],w.blackout_wp,len(w.blackouts),w.blackout_r,w.bo_stride,
            int(w.params.blackout_shape_id),w.buffers['step_blocked'],w.buffers['failed'],30.])
    assert int(theta.numpy()[0,0])==5
    assert float(norm.numpy()[0,0])==pytest.approx(5/30,abs=1e-5)

from zhang_xue.gpu.kernels.mission_v79_ds import _ds_v79,_deng_norm_v79

@wp.kernel
def _probe_d2_16_ds(out:wp.array2d(dtype=wp.float32)):
    a=_ds_v79(10000.0,13684.0,wp.float64(-1.6094379124341003),wp.float64(-2.302585092994046))
    out[0,0]=a[0];out[0,1]=a[1];out[0,2]=a[2]
    bad=_ds_v79(-2.0,3.0,wp.float64(-1.6094379124341003),wp.float64(-1.6094379124341003))
    out[1,0]=bad[0];out[1,1]=bad[1];out[1,2]=bad[2]


def test_d2_16_ds_asymmetric_near_conflict_fp64():
    from zhang_xue.belief.dempster_shafer import counts_to_canonical_ds_stable
    out=wp.zeros((2,3),dtype=wp.float32,device='cpu')
    wp.launch(_probe_d2_16_ds,dim=1,inputs=[out],device='cpu')
    oracle=counts_to_canonical_ds_stable(10000,13684,.8,.9)
    assert float(np.max(np.abs(out.numpy()[0]-oracle))) < 1.e-6,(out.numpy()[0],oracle)
    np.testing.assert_array_equal(out.numpy()[1],[0.,0.,1.])


def test_d2_18_common_random_numbers_not_shifted_by_fov_radius():
    from dataclasses import replace
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    a=GPUWorldV80Params(envs=1,device='cpu',seed=44,scene_v240=False,
                        fov_radius_m=50.0)
    b=replace(a,fov_radius_m=50.001)
    x=WarpParallelMissionV80(a);y=WarpParallelMissionV80(b)
    actions=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    for _ in range(2):
        x.step(actions,dest)
        y.step(actions,dest)
    lx=x.network.data;ly=y.network.data
    gx=lx['ledger_gen'].numpy()[:,:6,:,:]
    gy=ly['ledger_gen'].numpy()[:,:6,:,:]
    joint=(gx>=0)&(gy>=0)
    assert joint.sum()>3
    for k in ('ledger_pos','ledger_neg'):
        np.testing.assert_array_equal(lx[k].numpy()[:,:6,:,:][joint],
                                      ly[k].numpy()[:,:6,:,:][joint])


def test_d2_19_uq88_revisit_respects_one_lsb_floor_at_400s():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    n=WarpCompressedRadioNetworkV67(1,num_uavs=2,grid_w=2,device='cpu',
             aoi_ewma=True,aoi_eta=.02)
    cell=np.array([[1,-1]],dtype=np.int32)
    detections=np.array([[1,0]],dtype=np.int32)
    n.sense_batch(cell,detections,t_s=1)
    old=int(n.data['ledger_pos'].numpy()[0,0,0,1])
    assert old==256
    n.sense_batch(cell,np.array([[0,0]],np.int32),t_s=400)
    assert int(n.data['ledger_pos'].numpy()[0,0,0,1])>=1


def test_d2_07_production_neighbor82_factory_anti_farming_default():
    from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True)
    assert w.params.neighbor82_v377 and w.params.zhang_once_per_cell_v387
    assert w.params.enforce_xue_blackout_c3_v395 and w.params.zhang_require_truth_v395


def test_d2_11_zhang_max_and_xue_sum_on_delayed_two_origin_evidence():
    import torch
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    n=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=20,device='cpu',aoi_ewma=False)
    p=wp.to_torch(n.state.ledger_pos)
    g=wp.to_torch(n.state.ledger_gen)
    age=wp.to_torch(n.state.ledger_rx_age_s)
    p[0,6,0,7]=1;p[0,6,1,7]=1
    g[0,6,0,7]=1;g[0,6,1,7]=1
    age[0,6,0,7]=0.
    age[0,6,1,7]=math.log(2)/.02
    out=wp.zeros(3,dtype=wp.float32,device='cpu')
    wp.launch(_probe_d2_fuse,1,inputs=[n.state,out,6,7,10,.02,1,1],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.8,abs=.002)
    wp.launch(_probe_d2_fuse,1,inputs=[n.state,out,6,7,10,.02,1,0],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.88,abs=.002)
    wp.launch(_probe_d2_fuse,1,inputs=[n.state,out,6,7,999,.02,1,0],device='cpu')
    assert float(out.numpy()[0])==pytest.approx(.88,abs=.002)


def test_d2_10_blackout_reset_only_selected_world():
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    w=WarpParallelMissionV80(GPUWorldV80Params(envs=2,device='cpu',seed=44))
    a=w.buffers['blackout_aoi_steps'];b=w.buffers['blackout_staleness_norm']
    a.fill_(7);b.fill_(.25)
    w._reset_with_device_mask(wp.array(np.array([1,0],dtype=np.uint8),device='cpu'))
    np.testing.assert_array_equal(a.numpy()[0],np.zeros(6,dtype=np.int32))
    np.testing.assert_array_equal(a.numpy()[1],np.full(6,7,dtype=np.int32))
    np.testing.assert_array_equal(b.numpy()[0],np.zeros(6,dtype=np.float32))
    np.testing.assert_array_equal(b.numpy()[1],np.full(6,.25,dtype=np.float32))


def test_d2_10_legacy_resolver_drops_stale_destination_on_failed_or_blackout():
    from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
    from zhang_xue.gpu.kernels.inject_v67 import resolve_compact3_v67_unfailed
    n=WarpCompressedRadioNetworkV67(2,num_uavs=6,grid_w=20,device='cpu',
                                   routing_profile='legacy')
    dest=wp.full((2,6),6,dtype=wp.int32,device='cpu')
    pos=wp.zeros((2,6,2),dtype=wp.float32,device='cpu')
    codes=wp.full((2,6),1,dtype=wp.int32,device='cpu')
    mask=wp.zeros((2,6,3),dtype=wp.uint8,device='cpu')
    failed=wp.array(np.array([1,0],np.uint8),device='cpu')
    wp.launch(resolve_compact3_v67_unfailed,(2,6),inputs=[
        n.state,n.dims,codes,pos,dest,failed,mask],device='cpu')
    np.testing.assert_array_equal(dest.numpy(),np.full((2,6),-1,dtype=np.int32))
