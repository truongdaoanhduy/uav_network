import os,sys,json,hashlib,gc,time
from pathlib import Path
sys.path[:0]=['/root/uav-v421-continue','/root/uav-v421-continue/research/zhang_xue/src']
import torch
torch.set_num_threads(1)
from baselines_clean.unified_e2e_warp_adapter_v414 import WarpOneHopZeroSyncAdapter

def hashes(env):
 w=env.world;b=w.buffers
 arrays=[w.build_wp.numpy(),w.blackout_wp.numpy(),b['truth'].numpy()]
 out=[]
 for i in range(env.num_envs):
  h=hashlib.sha256()
  for a,stride in zip(arrays,[w.b_stride,w.bo_stride,1]):h.update(a[i*stride:(i+1)*stride].tobytes())
  out.append(h.hexdigest())
 return out
start=time.monotonic()
e=WarpOneHopZeroSyncAdapter(100,device='cpu',seed=1000000044,horizon=4);e.reset(seed=1000000044)
legacy=hashes(e);del e;gc.collect()
e=WarpOneHopZeroSyncAdapter(1,device='cpu',seed=2000000044,horizon=4)
result=[]
for i in range(1000):
 e.reset(seed=2000000044+i)
 result.append(hashes(e)[0])
 if (i+1)%100==0:print(json.dumps({'maps':i+1,'elapsed_s':time.monotonic()-start}),flush=True)
report=dict(legacy_root_seed=1000000044,legacy_worlds=100,legacy_unique_initial_map_hashes=len(set(legacy)),
 independent_test_base_seed=2000000044,independent_test_seeds=1000,independent_test_unique_initial_map_hashes=len(set(result)),
 independent_test_map_hashes=result,legacy_map_hashes=legacy,elapsed_s=time.monotonic()-start,
 scope='Canonical CPU buildings/blackouts/truth only; UAV positions excluded. This is not a 1000-episode policy evaluation or a concurrent CUDA allocation test.')
Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/seed-map-pure-uniqueness.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if not k.endswith('map_hashes')}),flush=True)
