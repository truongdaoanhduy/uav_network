"""Reproduce independent P3 audit defects and enforce fail-closed fixes.

Historical P3 logs/weights remain untouched. Canonical V133/Warp tests independent.
"""
from __future__ import annotations
import inspect
from pathlib import Path
import math
import pytest
import torch
from zhang_xue.gpu.state_v67 import HAS_WARP,wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from scripts.gpu.experimental_power_relay import (
    PowerRelayActor,ExperimentalPowerRelayWorld,
)

ROOT=Path(__file__).resolve().parents[1]
SC=ROOT/"research/zhang_xue/configs/scenario_v103_ds_only_1km.yaml"

def test_p3_docstring_accurately_describes_range_and_nonzero_SILENT_control():
    from scripts.gpu import experimental_power_relay as m
    doc=m.__doc__
    assert "[0.025, 0.1]" in doc
    assert "[0.01,0.1]" not in doc
    assert "SILENT" in doc and "HELLO" in doc

def test_silent_logprob_has_no_power_grad_even_when_power_decision_has_a_distribution():
    actor=PowerRelayActor(549)
    mask=torch.ones(4,6,8,dtype=torch.bool)
    raw=torch.randn(4,6,549)
    with torch.no_grad():
        actor.route_logits.weight.fill_(0)
        actor.route_logits.bias.fill_(-20)
        actor.route_logits.bias[0]=20.0
    chosen,power,logp=actor.sample(raw,mask,deterministic=True)
    assert chosen.eq(0).all()
    actor.zero_grad()
    logp.sum().backward()
    g=actor.power_beta.weight.grad
    assert g is None or torch.count_nonzero(g)==0

def test_PA_circuit_energy_matches_total_radio_DCPower_not_only_amp():
    from scripts.gpu.experimental_power_relay import radio_tx_dc_energy_j
    power=.025
    airtime=0.0012
    energy=radio_tx_dc_energy_j(power,airtime)
    assert energy==pytest.approx((.5+power/.2)*airtime)
    assert energy>(power/.2)*airtime

def test_PA_energy_compensated_before_depletion_decision():
    from scripts.gpu.experimental_power_relay import ExperimentalPowerRelayWorld
    code=inspect.getsource(ExperimentalPowerRelayWorld.step_experiment)
    p=code.index("correct_pa_energy_charge")
    q=code.index("_move_v80,E")
    assert p<q, "Post-depletion PA refund can resurrect battery without radio_alive"

@pytest.mark.skipif(not torch.cuda.is_available(),reason="RTX CUDA required")
def test_variable_data_power_rejected_by_default_until_HELLO_ACK_separation_exists():
    cfg=GPUWorldV80Params.from_yaml(SC,envs=1,device="cuda:0",seed=44,
                                   enable_peer=False,enable_data_mule=False)
    w=ExperimentalPowerRelayWorld(cfg)
    before=wp.to_torch(w.network.data["now"]).clone()
    xy=wp.from_torch(torch.zeros(1,6,2,dtype=torch.float32,device="cuda:0"))
    recipient=wp.from_torch(torch.zeros(1,6,dtype=torch.int32,device="cuda:0"))
    power=wp.from_torch(torch.full((1,6),.05,dtype=torch.float32,device="cuda:0"))
    with pytest.raises(ValueError,match="HELLO|ACK|control|frame"):
        w.step_experiment(xy,recipient,power)
    assert torch.equal(before,wp.to_torch(w.network.data["now"]))

@pytest.mark.skipif(not torch.cuda.is_available(),reason="RTX CUDA required")
def test_P100_no_peer_fullworld_is_matched_with_original_native_runtime():
    from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    cfg=GPUWorldV80Params.from_yaml(SC,envs=2,device="cuda:0",seed=44,
                                   enable_peer=False,enable_data_mule=False)
    native=WarpParallelMissionV80(cfg)
    experimental=ExperimentalPowerRelayWorld(cfg)
    for t in range(8):
        encoded=encode_actor_input_torch(wp.to_torch(native.buffers["obs"]),
                                         wp.to_torch(native.buffers["mask"]).float())
        disc=event_driven_comm_action_torch(encoded).int()
        recipient=torch.where(disc==1,7,0).int().contiguous()
        action=wp.from_torch(torch.zeros((2,6,2),device="cuda:0"))
        native.step(action,wp.from_torch(disc.contiguous()))
        experimental.step_experiment(action,wp.from_torch(recipient),
           wp.from_torch(torch.full((2,6),0.1,device="cuda:0")))
        for field in ("battery","positions","reward","episode_step"):
            assert torch.equal(wp.to_torch(native.buffers[field]),
                               wp.to_torch(experimental.buffers[field])), (field,t)
