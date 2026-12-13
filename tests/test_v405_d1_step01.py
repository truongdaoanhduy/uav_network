import torch
import warp as wp
import pytest
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

@pytest.mark.parametrize('asymmetric',['same','different'])
def test_v405_d1_01_real_v80_selects_reward_kernel(asymmetric):
    w=make_one_hop_world_v365(envs=1,seed=44,device='cpu',neighbor82_v377=True,learned_ack_power_v392=True,hello_frame_bytes=82,horizon=7)
    if asymmetric=='different':w.logme=w.logmf+0.123
    xy=wp.zeros((1,6,2),dtype=wp.float32,device='cpu')
    dest=wp.zeros((1,6),dtype=wp.int32,device='cpu')
    p=torch.full((1,6),.075,dtype=torch.float32)
    called=[]
    orig=w._launch
    def spy(kernel,*args,**kwargs):
        if 'reward' in kernel.key:called.append(kernel.key)
        return orig(kernel,*args,**kwargs)
    w._launch=spy
    w.step_radio_power(xy,dest,p,p,ack_power_w=p,strict=True)
    assert any(('fp32' in a) == (asymmetric=='same') for a in called if '_reward_' in a),called
    assert not bool(w.network.data['overflow'].numpy().any())
