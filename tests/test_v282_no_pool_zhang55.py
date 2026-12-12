"""V282: Zhang55 must not spend GPU kernels on five discarded 10x10 channels."""
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from zhang_xue.learners.actor_adapter import encode_actor_observation_v277

SCENARIO=Path(__file__).resolve().parents[1]/'research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml'


@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_local55_opt_in_skips_pool_only_but_preserves_every_action_input_and_rewards(device):
    wp.init()
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    kwargs=dict(envs=3,device=device,seed=44)
    p0=GPUWorldV80Params.from_yaml(SCENARIO,**kwargs)
    p1=GPUWorldV80Params.from_yaml(SCENARIO,emit_pooled_observation=False,**kwargs)
    a=WarpParallelMissionV80(p0)
    class RecordedWorld(WarpParallelMissionV80):
        def _launch(self,kernel,dim,inputs):
            self.kernel_names.append(kernel.__name__)
            return super()._launch(kernel,dim,inputs)
        def __init__(self,p):
            self.kernel_names=[]
            super().__init__(p)
    b=RecordedWorld(p1)
    assert '_observe_map_v79' not in b.kernel_names
    assert '_observe_map_v79' in [k.__name__ for k in [__import__('zhang_xue.gpu.kernels.mission_v79_reset_obs',fromlist=['_observe_map_v79'])._observe_map_v79]]
    def enc(w):
        raw=wp.to_torch(w.buffers['obs'])
        mask=wp.to_torch(w.buffers['mask']).float()
        local=local_ds_from_world_v280(w,learner_device=device)
        return encode_actor_observation_v277(raw,mask,'zhang_local55',local_ds=local)
    assert torch.equal(enc(a),enc(b))
    assert torch.count_nonzero(wp.to_torch(b.buffers['obs'])[...,14:514])==0
    for t in range(18):
        c=torch.full((3,6,2),0.2 if t%2 else -0.25,dtype=torch.float32,device=device)
        m=torch.ones((3,6),dtype=torch.int32,device=device)
        a.step(wp.from_torch(c),wp.from_torch(m))
        b.step(wp.from_torch(c),wp.from_torch(m))
        assert torch.equal(enc(a),enc(b)),t
        for field in ('truth','battery','reward','gcs_tp','gcs_fp','safety_reason','terminated'):
            assert torch.equal(wp.to_torch(a.buffers[field]),wp.to_torch(b.buffers[field])),(t,field)
        a.auto_reset_gpu();b.auto_reset_gpu()
    assert '_observe_map_v79' not in b.kernel_names


def test_legacy_default_still_computes_spatial_channels():
    p=GPUWorldV80Params.from_yaml(SCENARIO,envs=2,device='cpu',seed=44)
    w=WarpParallelMissionV80(p)
    raw=wp.to_torch(w.buffers['obs'])
    assert (raw[...,214:314]>0).any()  # initial ignorance U mass=1
