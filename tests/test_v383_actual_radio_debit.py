import torch
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365

def test_actual_radio_debit_never_temporarily_credits_battery_above_full():
    w=make_one_hop_world_v365(envs=1,seed=44,hello_frame_bytes=82,neighbor82_v377=True)
    w.buffers['battery'].fill_(1000.)
    w.buffers['battery_comp'].zero_()
    initial=float(w.buffers['battery'].numpy().max())
    maxima=[]
    original=w._launch
    def trace(kernel,dim,inputs):
        result=original(kernel,dim,inputs)
        maxima.append(float(w.buffers['battery'].numpy().max()))
        return result
    w._launch=trace
    w.step_radio_power(wp.zeros((1,6,2),dtype=wp.float32,device='cpu'),
        wp.zeros((1,6),dtype=wp.int32,device='cpu'),torch.full((1,6),.025),torch.full((1,6),.025))
    assert max(maxima)<=initial
    assert float(w.buffers['battery'].numpy().max())<initial
