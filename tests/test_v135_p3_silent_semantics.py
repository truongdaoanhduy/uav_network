"""V135 independent P3 logic reproduction: SILENT must not modulate HELLO/ACK.

Validates an *experimental* pathway. Canonical 30 algorithm files frozen.
"""
from __future__ import annotations
import pytest
import torch
from pathlib import Path
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from scripts.gpu.experimental_power_relay import ExperimentalPowerRelayWorld
from scripts.gpu.p3_paired_network_ablation import recipient_heuristic

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA needed")
def test_silent_power_does_not_change_any_physical_control_traffic_or_energy():
    cfg=GPUWorldV80Params.from_yaml(CONFIG,envs=2,device="cuda:0",seed=44055,
        enable_peer=True,enable_data_mule=True,noise_power_w=4.0e-11)
    low=ExperimentalPowerRelayWorld(cfg,allow_unverified_shared_frame_power=True)
    high=ExperimentalPowerRelayWorld(cfg,allow_unverified_shared_frame_power=True)
    xy=wp.from_torch(torch.zeros(2,6,2,device="cuda:0",dtype=torch.float32))
    silent=wp.from_torch(torch.zeros(2,6,device="cuda:0",dtype=torch.int32))
    plo=wp.from_torch(torch.full((2,6),0.025,device="cuda:0"))
    phi=wp.from_torch(torch.full((2,6),0.1,device="cuda:0"))
    had_hello=False
    for step in range(15):
        low.step_experiment(xy,silent,plo)
        high.step_experiment(xy,silent,phi)
        for name in ("battery","reward","positions","episode_step"):
            assert torch.equal(wp.to_torch(low.buffers[name]),
                               wp.to_torch(high.buffers[name])),(step,name)
        for name in ("stats_gcs","stats_peer","stats_retry","stats_mac_ack",
                     "tx_airtime","hello_rx_at_us","route_hop","route_expiry"):
            assert torch.equal(wp.to_torch(low.network.data[name]),
                               wp.to_torch(high.network.data[name])),(step,name)
        had_hello |= int(wp.to_torch(high.network.data["tx_airtime"]).sum().item())>0
    assert had_hello, "Probe must exercise at least HELLO transmission"

def test_silent_learned_tx_logprob_is_masked_because_silent_physically_moot():
    from scripts.gpu.experimental_power_relay import PowerRelayActor
    m=PowerRelayActor(549)
    obs=torch.randn(2,6,549)
    mask=torch.zeros(2,6,8,dtype=torch.bool)
    mask[:,:,0]=True
    dest,power,logp=m.sample(obs,mask,deterministic=True)
    assert dest.eq(0).all()
    m.zero_grad();logp.sum().backward()
    grad=m.power_beta.weight.grad
    assert grad is None or float(grad.abs().sum())==0.0

def test_p3_peer100_route_heuristic_not_equivalent_to_native_compact3():
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
    mask=torch.zeros(1,6,8,dtype=torch.bool)
    mask[...,0]=True
    mask[...,1]=True
    mask[...,7]=True
    p3=recipient_heuristic(mask)
    observation=torch.zeros(1,6,553,dtype=torch.float32)
    observation[...,9]=1.0  # This route-choice comparison requires living UAVs.
    observation[...,10]=0.0
    observation[...,-3:]=torch.tensor([1.,1.,1.])
    canonical=event_driven_comm_action_torch(observation)
    assert bool(p3.eq(7).all())
    assert bool(canonical.eq(2).all())
    assert not torch.equal(p3,canonical)
    observation[...,9]=0.0
    assert bool(event_driven_comm_action_torch(observation).eq(0).all())

def test_peer100_controlled_network_arm_uses_native_legacy_send_logic():
    """Ensure P3 100mW PEER comparator changes only topology/mule/noise flags.

    A changed application sender heuristic is a separate treatment, not a clean
    PEER intervention; use the same compact_3 local event-driven controller.
    """
    import inspect
    from scripts.gpu import p3_paired_network_ablation as m
    text=inspect.getsource(m.evaluate_one)
    assert 'name in ("baseline100_nopeer","peer100")' in text
    assert 'event_driven_comm_action_torch' in text
    assert 'own_enc=' in text or 'own_encoded=' in text
