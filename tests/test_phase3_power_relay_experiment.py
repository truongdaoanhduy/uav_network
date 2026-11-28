"""Experimental communication actions — never modify canonical MATD3/MASAC."""
from __future__ import annotations
import math
from pathlib import Path
import sys
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"research/zhang_xue/src"))
from scripts.gpu.experimental_power_relay import (
    TX_MIN_W,TX_MAX_W,GCS_CHOICE,PowerRelayActor,local_route_mask,
    ExperimentalPowerRelayWorld,scale_power_channel_rows,
)
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch

def test_tx_band_conforms_to_pre_registered_paper_range():
    assert TX_MIN_W==pytest.approx(0.025)
    assert TX_MAX_W==pytest.approx(0.1)
    assert 10*math.log10(TX_MIN_W*1000)==pytest.approx(13.9794,abs=0.002)
    assert 10*math.log10(TX_MAX_W*1000)==pytest.approx(20,abs=0.001)

def test_actor_has_trainable_discrete_recipient_and_continuous_power():
    from scripts.gpu.experimental_power_relay import ACTION_CHOICES
    a=PowerRelayActor(549)
    obs=torch.zeros(32,6,549,dtype=torch.float32)
    mask=torch.ones(32,6,ACTION_CHOICES,dtype=torch.bool)
    out,power,logp=a.sample(obs,mask)
    assert out.shape==(32,6) and power.shape==(32,6) and logp.shape==(32,6)
    assert bool(torch.isfinite(logp).all())
    assert bool(((power>=TX_MIN_W)&(power<=TX_MAX_W)).all())
    optimizer=torch.optim.Adam(a.parameters(),lr=0.005)
    optimizer.zero_grad()
    loss=-logp[0,0]+logp[1,1]+power.mean()
    loss.backward()
    assert a.power_beta.weight.grad is not None
    assert a.route_logits.weight.grad is not None
    assert a.power_beta.weight.grad.abs().sum().item()>0
    assert a.route_logits.weight.grad.abs().sum().item()>0
    optimizer.step()

def test_mask_only_silence_cannot_select_stale_peer():
    a=PowerRelayActor(549)
    obs=torch.randn(2,6,549)
    mask=torch.zeros(2,6,8,dtype=torch.bool)
    mask[...,0]=True
    selected,power,_=a.sample(obs,mask)
    assert selected.eq(0).all()
    assert power.min()>=TX_MIN_W-1e-6 and power.max()<=TX_MAX_W+1e-6

@pytest.mark.skipif(not torch.cuda.is_available(),reason="Warp CUDA unavailable")
def test_full_step_same_at_100mw_without_peer():
    import warp as wp
    params=GPUWorldV80Params.from_yaml(
        ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
        envs=2,device="cuda:0",seed=44,
        enable_peer=False,enable_data_mule=False)
    a=WarpParallelMissionV80(params)
    b=ExperimentalPowerRelayWorld(params)
    assert torch.equal(wp.to_torch(a.buffers["positions"]),wp.to_torch(b.buffers["positions"]))
    for k in range(8):
        raw=wp.to_torch(a.buffers["obs"])
        mask=wp.to_torch(a.buffers["mask"]).float()
        from zhang_xue.learners.actor_adapter import encode_actor_input_torch
        enc=encode_actor_input_torch(raw,mask)
        discrete=event_driven_comm_action_torch(enc).to(dtype=torch.int32)
        rec=torch.where(discrete==1,7,0)
        xy=wp.from_torch(torch.zeros((2,6,2),device="cuda:0"))
        pa=wp.from_torch(torch.full((2,6),0.1,device="cuda:0"))
        ra=a.step(xy,wp.from_torch(discrete.contiguous()))
        rb=b.step_experiment(xy,wp.from_torch(rec.int().contiguous()),pa)
        for field in ("reward","positions","battery","episode_step"):
            assert torch.allclose(wp.to_torch(a.buffers[field]),wp.to_torch(b.buffers[field]),atol=1e-5), (k,field)
        for field in ("stats_gcs","stats_retry","stats_drop","ledger_gen"):
            assert torch.equal(wp.to_torch(a.network.data[field]),wp.to_torch(b.network.data[field])), (k,field)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="Warp CUDA unavailable")
def test_per_uav_gain_scaling_kernel_and_readback():
    import warp as wp
    gains=wp.array(torch.ones(1,7,7,device="cuda:0"),dtype=wp.float32,device="cuda:0")
    power=wp.array(torch.tensor([[0.025,0.10,0.05,0.075,0.1,0.025]],device="cuda:0"),dtype=wp.float32,device="cuda:0")
    wp.launch(scale_power_channel_rows,dim=(1,6),inputs=[gains,power,0.1],device="cuda:0")
    actual=wp.to_torch(gains)[0]
    assert torch.allclose(actual[0],torch.full((7,),0.25,device="cuda:0"))
    assert torch.allclose(actual[1],torch.ones((7,),device="cuda:0"))
    assert torch.allclose(actual[2],torch.full((7,),0.5,device="cuda:0"))
    assert torch.allclose(actual[6],torch.ones((7,),device="cuda:0"))

@pytest.mark.skipif(not torch.cuda.is_available(),reason="Warp CUDA unavailable")
def test_recipient_action_has_direct_peer_route_validation():
    import warp as wp
    from scripts.gpu.experimental_power_relay import choose_experiment_recipient
    p=GPUWorldV80Params.from_yaml(ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml",
                                  envs=1,device="cuda:0",seed=44,enable_peer=True,enable_data_mule=True)
    w=ExperimentalPowerRelayWorld(p)
    s=w.network.data
    # Set receiver-local HELLO evidence, but do not require future global peer truth.
    def inject_state(field,index,value):
        t=wp.to_torch(s[field]);t[index]=value
    inject_state('radio_alive',(0,0),1)
    inject_state('dirty_dest',(0,0,1),1)
    inject_state('route_hop',(0,0,1),1)
    inject_state('route_expiry',(0,0,1),2000000)
    sel=torch.zeros(1,6,device="cuda:0",dtype=torch.int32)
    sel[0,0]=2  # choose UAV index1 (choice2)
    wp.launch(choose_experiment_recipient,dim=(1,6),inputs=[
        s["radio_alive"],s["dirty_dest"],s["route_hop"],s["route_expiry"],
        s["now"],wp.from_torch(sel),w.network._dest_buf],device="cuda:0")
    assert int(wp.to_torch(w.network._dest_buf)[0,0])==1
    inject_state('route_expiry',(0,0,1),0)
    wp.launch(choose_experiment_recipient,dim=(1,6),inputs=[
        s["radio_alive"],s["dirty_dest"],s["route_hop"],s["route_expiry"],
        s["now"],wp.from_torch(sel),w.network._dest_buf],device="cuda:0")
    assert int(wp.to_torch(w.network._dest_buf)[0,0])==-1
