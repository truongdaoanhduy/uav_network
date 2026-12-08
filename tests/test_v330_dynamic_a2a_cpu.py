"""V330 dynamic-radio experimental CPU checks, pinned source A2A oracle."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.kernels.phy_motion_v330 import (
    predict_rf_pose_v330,apply_source_snapshot_policy_v330,
)
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
from zhang_xue.gpu.runtime_v67 import WarpCompressedRadioNetworkV67
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"third_party/UavNetSim"))
from phy.sionna_rt import A2AChannelModel


def _gain_at_fraction(fraction):
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,device="cpu",
                                     routing_profile="dsdv",source_multichannel=True)
    pos_np=np.array([[[0.,0.,50.],[100.,0.,50.]]+[[300. + i*50,400.,50.] for i in range(4)]+[[0.,0.,0.]]],np.float32)
    cand=np.zeros((1,6,2),dtype=np.float32)
    cand[0,1,0]=25.  # grows to 125m after 1 second, exactly source counterexample
    pos=wp.array(pos_np,dtype=wp.float32,device="cpu")
    velocity=wp.array(cand,dtype=wp.float32,device="cpu")
    battery=wp.full((1,6),1000.,dtype=wp.float32,device="cpu")
    blocked=wp.zeros((1,),dtype=wp.uint8,device="cpu")
    rf=wp.zeros((1,7,3),dtype=wp.float32,device="cpu")
    gain=wp.zeros((1,7,7),dtype=wp.float32,device="cpu")
    wp.launch(predict_rf_pose_v330,dim=(1,7),inputs=[
        pos,velocity,battery,blocked,rf,net.state,float(fraction),1.,1.5],device="cpu")
    wp.launch(compute_channel_gain_v67,dim=(1,7),inputs=[
        rf, net.data["radio_alive"],
        wp.zeros((1,5),dtype=wp.float32,device="cpu"),
        wp.zeros((1,3),dtype=wp.int32,device="cpu"),
        gain,7,0,0,0,20,50.,4,12.,0,3,2],device="cpu")
    return float(gain.numpy()[0,0,1]), rf.numpy()


def test_moving_phy_warp_matches_source_A2A_at_0_500_1000ms():
    src=A2AChannelModel(SimpleNamespace(publish=lambda *a,**kw:None),
                        SimpleNamespace(has_line_of_sight=lambda a,b:True),
                        "free_space","urban")
    drones=[SimpleNamespace(identifier=i,coords=[0.,0.,50.]) for i in range(7)]
    drones[1].coords=[100.,0.,50.]
    observed=[]
    for t in (0,500_000,1_000_000):
        f=t/1_000_000
        gain,rf=_gain_at_fraction(f)
        drones[1].coords=[100.+25.*f,0.,50.]
        source_gain=src.estimates(t,drones,[0],[1])[(0,1)].nominal
        assert gain==pytest.approx(source_gain,rel=3e-5)
        assert rf[0,1,0]==pytest.approx(100.+25.*f,abs=1e-5)
        observed.append(gain)
    assert observed[1]/observed[0] == pytest.approx((100/112.5)**2,rel=1e-5)
    assert observed[2]/observed[0] == pytest.approx(0.64,rel=1e-5)
    assert observed[2] < observed[1] < observed[0]


def _world(dynamic):
    p=GPUWorldV80Params.from_yaml(
        ROOT/"research/zhang_xue/configs/production_uavnetsim_a2a_dsdv.yaml",
        envs=1,device="cpu",seed=44,
        routing_profile="dsdv",source_multichannel=True,
        cw_inclusive_upper=0,enable_strongest_capture=True,
        zhang_reward_no_shield=True,zhang_force_action=True,
        source_dynamic_phy_v330=dynamic,
    )
    return WarpParallelMissionV80(p)


def test_cpu_only_mode_guards():
    p=GPUWorldV80Params()
    p.source_dynamic_phy_v330=True
    with pytest.raises(ValueError,match="V330 moving PHY"):
        p.validate()


def test_v330_dynamic_network_full_motion_and_time_cpu():
    dyn=_world(True)
    static=_world(False)
    actions=wp.array(np.full((1,6,2),0.15,dtype=np.float32),device="cpu")
    discrete=wp.array(np.zeros((1,6),dtype=np.int32),device="cpu")
    starting=dyn.buffers["positions"].numpy().copy()
    # During V330 no other post-move eager gain update may override cached
    # source-style 100ms/1m per-link snapshots.
    def forbid_eager_poststep_phy(*args,**kwargs):
        raise AssertionError("Eager _update_phy() violates V330 source snapshot cache")
    dyn._update_phy=forbid_eager_poststep_phy
    result=dyn.step(actions,discrete)
    static.step(actions,discrete)
    assert int(dyn.network.data["now"].numpy()[0])==int(static.network.data["now"].numpy()[0])
    assert int(dyn.network.data["overflow"].numpy()[0])==0
    assert int(static.network.data["overflow"].numpy()[0])==0
    np.testing.assert_allclose(dyn.buffers["positions"].numpy(),
                               static.buffers["positions"].numpy(),rtol=2e-5,atol=3e-4)
    assert np.max(np.abs(dyn.buffers["positions"].numpy()-starting))>0.01
    assert np.isfinite(dyn.network.data["gain"].numpy()).all()
    assert np.isfinite(result[2].numpy()).all()
    assert int(dyn.network.data["now"].numpy()[0])>0

def test_snapshot_cache_matches_source_100ms_or_1m_at_sampled_times():
    net=WarpCompressedRadioNetworkV67(1,num_uavs=6,grid_w=2,q_cap=8,device="cpu",
                                     routing_profile="dsdv",source_multichannel=True)
    positions=np.array([[[0.,0.,50.],[100.,0.,50.]]+
                        [[400.+i*30,400.,50.] for i in range(4)]+
                        [[0.,0.,0.]]],np.float32)
    v=np.zeros((1,6,2),np.float32)
    v[0,1,0]=25.
    pos=wp.array(positions,dtype=wp.float32,device="cpu")
    cand=wp.array(v,dtype=wp.float32,device="cpu")
    bat=wp.full((1,6),1000.,dtype=wp.float32,device="cpu")
    blocked=wp.zeros((1,),dtype=wp.uint8,device="cpu")
    rf=wp.zeros((1,7,3),dtype=wp.float32,device="cpu")
    gain=wp.zeros((1,7,7),dtype=wp.float32,device="cpu")
    last=wp.full((1,7,7),-1,dtype=wp.int32,device="cpu")
    episode=wp.full((1,7,7),-1,dtype=wp.int32,device="cpu")
    tx=wp.zeros((1,7,7,3),dtype=wp.float32,device="cpu")
    rx=wp.zeros((1,7,7,3),dtype=wp.float32,device="cpu")
    src=A2AChannelModel(SimpleNamespace(publish=lambda *a,**kw:None),
                        SimpleNamespace(has_line_of_sight=lambda a,b:True),
                        "free_space","urban")
    drones=[SimpleNamespace(identifier=i,coords=[0.,0.,50.]) for i in range(7)]
    stamps=[]
    for t in (0,20_000,40_000,60_000,100_000,200_000):
        now=net.data["now"].numpy()
        now[0]=t
        wp.copy(net.data["now"],wp.array(now,dtype=wp.int32,device="cpu"))
        f=t/1_000_000.
        wp.launch(predict_rf_pose_v330,dim=(1,7),inputs=[
            pos,cand,bat,blocked,rf,net.state,float(f),1.,1.5],device="cpu")
        wp.launch(compute_channel_gain_v67,dim=(1,7),inputs=[
            rf,net.data["radio_alive"],
            wp.zeros((1,5),dtype=wp.float32,device="cpu"),
            wp.zeros((1,3),dtype=wp.int32,device="cpu"),
            gain,7,0,0,0,20,50.,4,12.,0,3,2],device="cpu")
        wp.launch(apply_source_snapshot_policy_v330,dim=(1,7,7),inputs=[
            net.state,rf,gain,last,episode,tx,rx,blocked],device="cpu")
        drones[0].coords=[0.,0.,50.]
        drones[1].coords=[100.+25.*f,0.,50.]
        upstream=src.estimates(t,drones,[0],[1])[(0,1)].nominal
        warp_gain=float(net.data["gain"].numpy()[0,0,1])
        assert warp_gain==pytest.approx(upstream,rel=3e-5)
        stamps.append(int(last.numpy()[0,0,1]))
    assert stamps==[0,0,40_000,40_000,100_000,200_000]
