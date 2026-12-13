"""V413 P3 1024 env / 36 tick CUDA targeted stress (NO optimizer)."""
import json,time
import numpy as np,torch,warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
envs=1024
w=make_one_hop_world_v365(envs=envs,seed=44,device='cuda:0',horizon=12,neighbor82_v377=True,hello_frame_bytes=82,learned_ack_power_v392=True)
xy=wp.array(np.full((envs,6,2),.2,dtype=np.float32),dtype=wp.float32,device='cuda:0')
dst=wp.array(np.full((envs,6),7,dtype=np.int32),dtype=wp.int32,device='cuda:0')
t0=time.perf_counter()
for tick in range(36):
    if tick > 0 and tick % 12 == 0:
        w.reset()
        print('RESET_BEFORE_STEP',tick + 1,flush=True)
    obs,mask,reward,terminated,truncated,done=w.step(xy,dst)
    if tick in (0,11,23,35):
        wp.synchronize_device('cuda:0')
        r=wp.to_torch(reward)
        ov=wp.to_torch(w.network.data['overflow'])
        print('STEP',tick+1,'reward_is_finite',bool(torch.isfinite(r).all()),'overflow_total',int(ov.sum()),'done',int(wp.to_torch(done).sum()),'pdr_offered',int(wp.to_torch(w.network.data['pdr_gcs_offered']).sum()),'pdr_received',int(wp.to_torch(w.network.data['pdr_gcs_received']).sum()),flush=True)
wp.synchronize_device('cuda:0')
obs=wp.to_torch(obs)
overflow=wp.to_torch(w.network.data['overflow'])
print('FINAL',json.dumps({'envs':envs,'ticks':36,'observation_shape':tuple(obs.shape),'finite_obs':bool(torch.isfinite(obs).all()),'overflow_sum':int(overflow.sum()),'seconds':round(time.perf_counter()-t0,2)}),flush=True)
assert bool(torch.isfinite(obs).all()) and int(overflow.sum())==0
print('V413_1024ENV_36TICK_CUDA_PASS',flush=True)
