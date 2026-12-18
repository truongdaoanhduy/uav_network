import sys
sys.path[:0]=['/root/uav-v421-continue','/root/uav-v421-continue/research/zhang_xue/src']
import warp as wp
wp.config.cpu_compiler_flags=''
wp.init()
from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_v387
print('allocate',flush=True)
d=wp.full(1,1,dtype=wp.uint8,device='cpu');a=wp.zeros((1,400),dtype=wp.float32,device='cpu');b=wp.zeros_like(a)
print('launch',flush=True)
wp.launch(reset_gcs_info_v387,(1,400),inputs=[d,a,b],device='cpu')
print('PASS',a.numpy().sum(),flush=True)
