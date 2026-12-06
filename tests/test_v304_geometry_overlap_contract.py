"""User-confirmed V304 map contract: radio blackouts MAY overlap buildings.

Buildings are impenetrable target-exclusion footprints, radio blackouts are
an independent channel outage layer. A target may lie in blackout but never
inside a building. Intersections are permitted, NOT required for every scene.
"""
from pathlib import Path
import numpy as np
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80

SC=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml'


def test_user_requested_building_blackout_overlap_is_legal():
    params=GPUWorldV80Params.from_yaml(
        SC,envs=16,seed=44,device='cpu',
        cw_inclusive_upper=0,enable_strongest_capture=True,
        zhang_force_action=True,zhang_reward_no_shield=True,
        emit_pooled_observation=False,
    )
    w=WarpParallelMissionV80(params)
    b=w.build_wp.numpy().reshape(16,params.num_buildings,-1)
    blackout=w.blackout_wp.numpy().reshape(16,params.num_blackouts,-1)
    truth=w.buffers['truth'].numpy()
    assert not w.buffers['geometry_error'].numpy().any()
    assert np.all(truth.sum(axis=1)==15)

    overlapping_worlds=0
    targets_in_building=0
    targets_in_blackout=0
    for e in range(16):
        has_overlap=False
        for bx,by,hx,negative_hy,*_ in b[e]:
            assert negative_hy<0.0
            for cx,cy,radius in blackout[e]:
                # Metric circle / axis-aligned rectangular footprint test.
                qx=max(abs((int(cx)+0.5)*50.0-float(bx))-float(hx),0.0)
                qy=max(abs((int(cy)+0.5)*50.0-float(by))-float(-negative_hy),0.0)
                if qx*qx+qy*qy<float(radius)**2:
                    has_overlap=True
        overlapping_worlds+=int(has_overlap)
        for cid in np.flatnonzero(truth[e]):
            x=(int(cid)%20+0.5)*50.0
            y=(int(cid)//20+0.5)*50.0
            if any(abs(x-bx)<hx and abs(y-by)<-ny for bx,by,hx,ny,*_ in b[e]):
                targets_in_building+=1
            if any((x-(int(cx)+0.5)*50.0)**2+
                   (y-(int(cy)+0.5)*50.0)**2 < float(r)**2
                   for cx,cy,r in blackout[e]):
                targets_in_blackout+=1
    # Seed 44 demonstrates real overlapping scenes are NOT marked as invalid.
    # No per-scene overlap requirement: only that overlap is not prohibited.
    assert overlapping_worlds>0
    assert targets_in_building==0
    assert targets_in_blackout>0


def test_overlapped_blackout_and_building_apply_independently_to_phy():
    """Blackout wins for a radio endpoint; outside radios retain a valid link.

    Caveat: crossing a blackout area with both endpoints OUTSIDE does not by
    itself drop the link in this model; its predicate is endpoint based.
    """
    import warp as wp
    from zhang_xue.gpu.kernels.phy_v67 import (
        compute_channel_gain_v67,compute_channel_gain_v67_np,
    )
    # Building rectangle 120x120 at (525,525); blackout centered at same
    # location with radius 100m, so their footprints DO overlap.
    buildings=np.array([[525.,525.,60.,-60.,110.]],dtype=np.float32)
    blackouts=np.array([[10,10,100]],dtype=np.int32)
    # UAV0 is OUTSIDE the building but INSIDE blackout; valid physical position.
    positions=np.array([[[610.,525.,50.],[700.,525.,50.],[800.,525.,50.]]],dtype=np.float32)
    expected=compute_channel_gain_v67_np(
        positions,buildings,blackouts,0,20,50.,
        obstacle_model='uavnetsim_a2a',blackout_shape='circle_m')
    assert np.all(expected[0,0,:]==0.0)
    assert np.all(expected[0,:,0]==0.0)
    assert expected[0,1,2]>0.0
    device='cpu'
    result=wp.zeros((1,3,3),dtype=wp.float32,device=device)
    wp.launch(compute_channel_gain_v67,dim=(1,3),inputs=[
        wp.array(positions,dtype=wp.float32,device=device),
        wp.array(np.ones((1,3),dtype=np.uint8),dtype=wp.uint8,device=device),
        wp.array(buildings,dtype=wp.float32,device=device),
        wp.array(blackouts,dtype=wp.int32,device=device),
        result,3,1,1,0,20,50.,4,12.,1,1,2,
    ],device=device)
    np.testing.assert_allclose(result.numpy(),expected,rtol=3e-4,atol=1e-16)
