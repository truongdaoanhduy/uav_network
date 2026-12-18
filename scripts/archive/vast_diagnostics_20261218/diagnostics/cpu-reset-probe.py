import warp as wp
from zhang_xue.gpu.kernels.diagnostic_reset_v383 import reset_routing_scratch_v414
wp.init()
selected=wp.ones(1,dtype=wp.uint8,device='cpu')
mask=wp.zeros((1,6,8),dtype=wp.uint8,device='cpu')
dest=wp.full((1,6),7,dtype=wp.int32,device='cpu')
wp.launch(reset_routing_scratch_v414,(1,6),[selected,mask,dest],device='cpu')
assert (dest.numpy()==0).all()
assert (mask.numpy()[:,:,0]==1).all()
print('CPU_RESET_PASS',wp.__version__,flush=True)
