"""V306 opt-in swept physical penalty: preserve V305 instantaneous Zhang baseline."""
import numpy as np
import pytest
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284

def _buffers(device="cpu", final_a=(150., 100.), final_b=(100., 115.), vb=(0., -50.), building=(125., 100., 5., -10.)):
    wp.init()
    pos = np.zeros((1, 6, 3), np.float32)
    vel = np.zeros((1, 6, 3), np.float32)
    pos[0,0,:2] = final_a
    pos[0,1,:2] = final_b
    vel[0,0,:2] = (50., 0.)
    vel[0,1,:2] = vb
    pos_prev = pos[:,:,:2].copy() - vel[:,:,:2]
    battery = np.zeros((1,6), np.float32)
    battery[0,:2] = 1000.
    d=device
    return dict(pos=wp.array(pos,device=d),pos_prev=wp.array(pos_prev,device=d),vel=wp.array(vel,device=d),
                battery=wp.array(battery,device=d),
                buildings=wp.array(np.array([building],np.float32),device=d),
                reward=wp.zeros(1,dtype=wp.float32,device=d),
                components=wp.zeros((1,8),dtype=wp.float32,device=d),
                safety_reason=wp.zeros(1,dtype=wp.uint8,device=d),
                counts=wp.zeros((1,3),dtype=wp.int32,device=d),
                blocked=wp.zeros(1,dtype=wp.uint8,device=d))

def _baseline(d,device):
    wp.launch(_zhang_penalty_v284,dim=1,inputs=[
        d['pos'],d['battery'],d['buildings'],1,1,50.,
        d['reward'],d['components'],d['safety_reason'],d['counts'],d['blocked'],30.,20.
    ],device=device)

def _supplement(d,device):
    from zhang_xue.gpu.zhang_no_shield_v284 import _extra_swept_penalty_v306
    wp.launch(_extra_swept_penalty_v306,dim=1,inputs=[
        d['pos'],d['pos_prev'],d['battery'],d['buildings'],1,1,50.,
        d['reward'],d['components'],d['safety_reason'],d['counts'],d['blocked'],30.
    ],device=device)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_crossing_building_and_peer_is_missed_by_baseline_but_detected_in_optin(device):
    # A: (100,100)->(150,100); B: (100,165)->(100,115).
    # Both endpoints are >50m apart, but min separation <50m.
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    d=_buffers(device=device)
    _baseline(d,device)
    assert d['counts'].numpy().tolist()==[[0,0,0]]
    _supplement(d,device)
    assert d['counts'].numpy().tolist()==[[1,2,0]]
    assert int(d['safety_reason'].numpy()[0])==6
    assert float(d['reward'].numpy()[0])==pytest.approx(-90.)

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_swept_optin_does_not_count_an_endpoint_violation_twice(device):
    # Ending inside a building and within the unsafe peer separation:
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    d=_buffers(device=device, final_a=(125.,100.), final_b=(125.,115.), building=(125.,100.,8.,-10.))
    _baseline(d,device)
    original=d['counts'].numpy().copy()
    assert original[0,0]==1 and original[0,1]==2
    _supplement(d,device)
    np.testing.assert_array_equal(d['counts'].numpy(),original)


def test_swept_optin_full_world_dispatch_and_disabled_baseline():
    from pathlib import Path
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    root=Path(__file__).resolve().parents[1]
    scenario=root/"research/zhang_xue/configs/scenario_v298_uavnetsim_warp_a2a_t15_b10_no_network3.yaml"
    p0=GPUWorldV80Params.from_yaml(scenario,envs=1,device="cpu",
        cw_inclusive_upper=0,enable_strongest_capture=True,
        zhang_force_action=True,zhang_reward_no_shield=True,emit_pooled_observation=False)
    assert not p0.swept_penalty_optin
    with pytest.raises(ValueError,match="requires Zhang no-shield"):
        GPUWorldV80Params(swept_penalty_optin=True).validate()
    p=GPUWorldV80Params.from_yaml(scenario,envs=1,device="cpu",
        cw_inclusive_upper=0,enable_strongest_capture=True,
        zhang_force_action=True,zhang_reward_no_shield=True,
        swept_penalty_optin=True,emit_pooled_observation=False)
    class TracedWorld(WarpParallelMissionV80):
        def __init__(self,params):
            self.launched=[]
            super().__init__(params)
        def _launch(self,kernel,dim,inputs):
            self.launched.append(kernel.__name__)
            return super()._launch(kernel,dim,inputs)
    world=TracedWorld(p)
    world.step(
        wp.zeros((1,6,2),dtype=wp.float32,device="cpu"),
        wp.zeros((1,6),dtype=wp.int32,device="cpu"),
    )
    assert world.launched.index("_extra_swept_penalty_v306")>world.launched.index("_zhang_penalty_v284")
    assert np.isfinite(world.buffers["reward"].numpy()).all()
    np.testing.assert_allclose(
        world.buffers["reward_components"].numpy().sum(-1),
        world.buffers["reward"].numpy(),rtol=5e-5,atol=2e-4)
