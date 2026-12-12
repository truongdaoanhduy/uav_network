import numpy as np
import warp as wp
from zhang_xue.gpu.zhang_no_shield_v284 import _zhang_penalty_v284
wp.init()
positions=np.zeros((1,6,3),dtype=np.float32)
positions[0,:,0]=np.array([100,105,300,400,500,600],dtype=np.float32)
positions[0,:,1]=100
battery=np.array([[100,0,100,100,100,100]],dtype=np.float32)
def W(x,dtype=None): return wp.array(x,dtype=(dtype or (wp.uint8 if x.dtype==np.uint8 else wp.float32)),device='cpu')
counts=wp.zeros((1,3),dtype=wp.int32,device='cpu')
reward=wp.zeros(1,dtype=wp.float32,device='cpu'); comp=wp.zeros((1,5),dtype=wp.float32,device='cpu'); flags=wp.zeros(1,dtype=wp.uint8,device='cpu')
wp.launch(_zhang_penalty_v284,dim=1,inputs=[W(positions),W(battery),W(np.zeros((1,4),np.float32)),0,0,50.,reward,comp,flags,counts,W(np.zeros(1,np.uint8)),30.,20.],device='cpu')
wp.synchronize()
print('D1-01: collision_count=',counts.numpy()[0,1], 'expected=1 (living UAV sees depleted UAV)')
assert counts.numpy()[0,1]==1, 'REPRODUCED: deceased drone is invisible to living drone collision penalty'
