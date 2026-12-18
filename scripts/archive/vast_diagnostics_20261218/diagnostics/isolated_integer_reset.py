import warp as wp
wp.config.cpu_compiler_flags=''
wp.config.use_precompiled_headers=False
wp.set_module_options({'enable_backward':False})
@wp.kernel
def integer_reset(done:wp.array(dtype=wp.uint8),a:wp.array(dtype=wp.int32),b:wp.array(dtype=wp.int32)):
 e=wp.tid()
 if done[e]!=wp.uint8(0):
  a[e]=-1
  b[e]=-1
if __name__=='__main__':
 wp.init();d=wp.full(1,1,dtype=wp.uint8,device='cpu');a=wp.zeros(1,dtype=wp.int32,device='cpu');b=wp.zeros_like(a)
 wp.launch(integer_reset,1,inputs=[d,a,b],device='cpu')
 print('INTEGER_KERNEL_PASS',a.numpy(),b.numpy(),flush=True)
