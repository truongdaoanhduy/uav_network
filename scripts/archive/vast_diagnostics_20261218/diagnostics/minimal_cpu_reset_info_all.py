import sys
sys.path[:0]=['/root/uav-v421-continue','/root/uav-v421-continue/research/zhang_xue/src']
import warp as wp
wp.config.cpu_compiler_flags=''
wp.init()
from scripts.gpu.gcs_information_gain_v387 import reset_gcs_info_v387,reset_gcs_info_frozen_v407,_reset_gcs_info_cache_v395
print('allocate',flush=True)
d=wp.full(1,1,dtype=wp.uint8,device='cpu');a=wp.zeros((1,400),dtype=wp.float32,device='cpu');b=wp.zeros_like(a);f=wp.zeros((1,400),dtype=wp.uint8,device='cpu');ep=wp.zeros(1,dtype=wp.int32,device='cpu');st=wp.zeros_like(ep)
print('launch1',flush=True);wp.launch(reset_gcs_info_v387,(1,400),inputs=[d,a,b],device='cpu')
print('launch2',flush=True);wp.launch(reset_gcs_info_frozen_v407,(1,400),inputs=[d,f],device='cpu')
print('launch3',flush=True);wp.launch(_reset_gcs_info_cache_v395,1,inputs=[d,ep,st],device='cpu')
print('PASS',a.numpy().sum(),flush=True)
