"""V331 canonical HELLO 90B + Zhang60 vs frozen V313 HELLO110 + Zhang95."""
from zhang_xue.gpu.network_view_v418_handle_hello_v67 import NV418_handle_hello_v67_0,NV418_handle_hello_v67_1
from pathlib import Path
import numpy as np
import pytest
import warp as wp

from scripts.gpu import train_fullflow_v331, train_fullflow
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
from zhang_xue.gpu.state_v67 import NetworkBuffersV67,SimDimsV67,UPSTREAM_HELLO_US,HELLO_V89_TX_US
from zhang_xue.gpu.kernels.events_v67 import _frame_airtime_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.kernels.mac_v67 import _handle_hello_v67
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from zhang_xue.learners.actor_adapter import actor_observation_dim_v277,encode_actor_observation_v277


@wp.kernel
def _sample_hello_airtime(s:NetworkBuffersV67,d:SimDimsV67,out:wp.array(dtype=wp.int32)):
    e=wp.tid()
    out[e]=_frame_airtime_v67(s.active_slot,s.q_entries,s.q_type,s.state,d,e,0)


def _fixture(mode_v331=True):
    launch=(train_fullflow_v331 if mode_v331 else train_fullflow)
    return GPUWorldV80Params.from_yaml(
        launch.SCENARIO,envs=1,device="cpu",seed=44,
        **launch.canonical_network_overrides(),
        zhang_force_action=True,zhang_reward_no_shield=True,
        strict_braking_terminate=False,emit_pooled_observation=False,
    )


def test_scientific_identity_frozen_and_new_v331_differs_only_hello_telemetry():
    old=_fixture(False)
    new=_fixture(True)
    assert old.obs_schema_v2 and not new.obs_schema_v2
    assert {k:v for k,v in vars(old).items() if k!='obs_schema_v2'} == {
        k:v for k,v in vars(new).items() if k!='obs_schema_v2'}
    assert train_fullflow.verify_profile_source()["profile"]=="V313_MATD3_DSDV_A2A_ONE_FLOW"
    assert train_fullflow_v331.verify_profile_source()["profile"]=="V331_MATD3_DSDV_A2A_ONE_FLOW"
    cmd=train_fullflow_v331.build_command(['--smoke','--output','/tmp/v331-only.json'])
    assert '--canonical-v331' in cmd and '--canonical-v313' not in cmd
    assert cmd[cmd.index('--actor-observation-mode')+1]=='zhang_eq26_footprint60'
    assert train_fullflow_v331.SCENARIO.is_file()
    assert train_fullflow.SCENARIO.is_file()


def test_cpu_warp_dsdv_hello_is_source90_and_actor_raw514():
    p=_fixture(True)
    world=WarpParallelMissionV80(p)
    n=world.network
    assert n.dims.enable_peer_telemetry == 0
    assert int(world.buffers['obs'].shape[-1])==514
    assert (UPSTREAM_HELLO_US,HELLO_V89_TX_US)==(360,440)
    out=wp.zeros((1,),dtype=wp.int32,device="cpu")
    wp.launch(_sample_hello_airtime,dim=1,inputs=[n.state,n.dims,out],device="cpu")
    assert int(out.numpy()[0])==UPSTREAM_HELLO_US
    raw=world.buffers["obs"].numpy()
    assert raw.shape==(1,6,514)
    assert np.isfinite(raw).all()
    assert int(world.buffers["mask"].shape[-1])==3
    # Native-cell F/U no longer requires V89 received-pose HELLO.
    ds=local_ds_from_world_v280(world,learner_device="cpu")
    assert tuple(ds.shape)==(1,6,2)
    assert np.isfinite(ds.numpy()).all()


def test_actor60_has_no_hello_pose_slots_and_correct_values_numpy_and_torch():
    import torch
    raw=np.zeros((2,6,514),np.float32)
    raw[...,9]=0.375 # source GCS distance restored in encoder
    raw[...,4]=1.0  # source SoC alive flag
    mask=np.zeros((2,6,3),np.uint8);mask[...,0]=1;mask[...,1]=1
    local=np.zeros((2,6,2),np.float32);local[...,0]=0.4;local[...,1]=0.6
    field=np.ones((2,6,40),np.float32) # all padded / unseen
    result_np=encode_actor_observation_v277(
        raw,mask,'zhang_eq26_footprint60',local_ds=local,building_fov=field)
    result_t=encode_actor_observation_v277(
        torch.from_numpy(raw),torch.from_numpy(mask),'zhang_eq26_footprint60',
        local_ds=torch.from_numpy(local),building_fov=torch.from_numpy(field))
    assert result_np.shape==(2,6,60)
    np.testing.assert_array_equal(result_np,result_t.numpy())
    np.testing.assert_allclose(result_np[...,14:17],np.broadcast_to([0.4,0.6,0.375],(2,6,3)),rtol=0,atol=1e-6)
    np.testing.assert_allclose(result_np[...,-3:],np.broadcast_to([1.,1.,0.],(2,6,3)),rtol=0,atol=0)
    assert actor_observation_dim_v277(514,'zhang_eq26_footprint60',3)==60
    assert actor_observation_dim_v277(549,'zhang_eq26_footprint95',3)==95
    with pytest.raises(ValueError,match='requires raw514'):
        actor_observation_dim_v277(549,'zhang_eq26_footprint60',3)
    with pytest.raises(ValueError,match='requires raw514'):
        encode_actor_observation_v277(np.zeros((2,6,549),np.float32),mask,
            'zhang_eq26_footprint60',local_ds=local,building_fov=field)

@wp.kernel
def _synthetic_route_hello(s:NetworkBuffersV67,d:SimDimsV67):
    e=wp.tid()
    s.now[e]=600_000
    s.hello_active_at_us[e,1]=500_000
    s.hello_active_pose[e,1,0]=150.0
    s.hello_active_pose[e,1,1]=110.0
    s.hello_active_pose[e,1,2]=5.0
    s.hello_active_pose[e,1,3]=2.0
    s.hello_dv_seq[e,1,1]=4
    s.hello_dv_hop[e,1,1]=wp.int8(1)
    s.hello_dv_dist[e,1,1]=wp.int8(0)
    _handle_hello_v67(NV418_handle_hello_v67_0(dsdv_active_trigger_id=s.dsdv_active_trigger_id,dsdv_control_enqueued=s.dsdv_control_enqueued,dsdv_control_lost=s.dsdv_control_lost,dsdv_ctrl_arrival=s.dsdv_ctrl_arrival,dsdv_ctrl_count=s.dsdv_ctrl_count,dsdv_ctrl_head=s.dsdv_ctrl_head,dsdv_ctrl_ids=s.dsdv_ctrl_ids,dsdv_last_nh=s.dsdv_last_nh,dsdv_seen_ids=s.dsdv_seen_ids,dsdv_trigger_rebroadcast=s.dsdv_trigger_rebroadcast,dsdv_trigger_rx=s.dsdv_trigger_rx,hello_active_at_us=s.hello_active_at_us,hello_active_pose=s.hello_active_pose,hello_active_xyz=s.hello_active_xyz,hello_dv_dist=s.hello_dv_dist,hello_dv_hop=s.hello_dv_hop,hello_dv_mask=s.hello_dv_mask,hello_dv_seq=s.hello_dv_seq),NV418_handle_hello_v67_1(hello_pending=s.hello_pending,hello_rng=s.hello_rng,hello_rx_at_us=s.hello_rx_at_us,hello_rx_pose=s.hello_rx_pose,hello_rx_xyz=s.hello_rx_xyz,now=s.now,overflow=s.overflow,radio_alive=s.radio_alive,route_dist=s.route_dist,route_expiry=s.route_expiry,route_hop=s.route_hop,route_mask=s.route_mask,route_seq=s.route_seq,route_xyz=s.route_xyz,stats_control_generated_v312=s.stats_control_generated_v312,tx_arrival_next=s.tx_arrival_next),d,e,0,1)
