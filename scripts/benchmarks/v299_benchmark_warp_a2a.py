"""Actual NVIDIA Warp CUDA kernel timing on the same scene as original upstream RT."""
import json,time,statistics,sys,argparse
from pathlib import Path
import numpy as np
import warp as wp
p = argparse.ArgumentParser(description="Warm Warp CUDA A2A channel-gain kernel benchmark")
p.add_argument("--data-dir", type=Path, required=True)
p.add_argument("--output", type=Path, default=None)
a = p.parse_args()
B = a.data_dir.resolve()
repo = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(repo/'research/zhang_xue/src'), str(repo)]
from zhang_xue.gpu.kernels.phy_v67 import compute_channel_gain_v67
geom=json.loads((B/'geometry_v298_seed44.json').read_text())
layouts={'v298_spawn':geom['positions'],
         'spread':[[120.,150.,50.],[350.,350.,50.],[650.,350.,50.],[850.,650.,50.],[550.,820.,50.],[900.,120.,50.],[0.,0.,0.]]}
results={'gpu':'NVIDIA RTX 3060 12 GiB','warp':wp.__version__,'method':'per-launch python wall clock including wp.synchronize_device, preallocated buffers, warmed CUDA','layouts':{}}
for name,positions in layouts.items():
 results['layouts'][name]={}
 for E in [1,128,1024]:
  xyz=np.broadcast_to(np.asarray(positions,np.float32)[None,:,:],(E,7,3)).copy()
  b=np.tile(np.asarray(geom['buildings'],np.float32),(E,1))
  zeros=np.zeros((1,3),np.int32)
  pos=wp.array(xyz,dtype=wp.float32,device='cuda:0')
  alive=wp.array(np.ones((E,7),np.uint8),dtype=wp.uint8,device='cuda:0')
  building=wp.array(b,dtype=wp.float32,device='cuda:0')
  blackout=wp.array(zeros,dtype=wp.int32,device='cuda:0')
  gain=wp.zeros((E,7,7),dtype=wp.float32,device='cuda:0')
  args=[pos,alive,building,blackout,gain,7,10,0,0,20,50.,4,12.,10,0,2]
  # Compile before timing; a median 5 warm and 30 measured launches.
  for _ in range(5):
   wp.launch(compute_channel_gain_v67,dim=(E,7),inputs=args,device='cuda:0')
   wp.synchronize_device('cuda:0')
  samples=[]
  for _ in range(70):
   start=time.perf_counter()
   wp.launch(compute_channel_gain_v67,dim=(E,7),inputs=args,device='cuda:0')
   wp.synchronize_device('cuda:0')
   samples.append((time.perf_counter()-start)*1000)
  m=statistics.median(samples)
  results['layouts'][name][str(E)]={'median_ms':m,'p95_ms':float(np.percentile(samples,95)),'min_ms':min(samples),'n':len(samples),'links_computed':42*E,'gcs_gain_to_uav_0':float(gain.numpy()[0,6,0])}
  print('WARP',name,'envs',E,'links',E*42,'median_ms',round(m,4),'p95_ms',round(float(np.percentile(samples,95)),4),flush=True)
output=(a.output or B/'benchmark_warp_results.json')
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(results,indent=2))
print('WARP_BENCHMARK_COMPLETE',flush=True)
