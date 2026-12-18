"""Verify early legacy-scope guards leave accepted E1024 main learning unchanged."""
from pathlib import Path
import os,subprocess,json,time,shutil
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while True:
 p=Path('/proc/6504/cmdline')
 if not p.exists() or b'post_release_gpu_tests.py' not in p.read_bytes():break
 time.sleep(5)
root=Path('/root/uav-v421-guarded-release4000')
if root.exists():raise FileExistsError('Choose a fresh guarded-source folder')
shutil.copytree('/root/uav-v421-release4000',root,
                ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
for name in ('contact_execution_scope_v421.py','unified_e2e_training_v414.py','unified_e2e_cli_v414.py'):
 shutil.copyfile(base/'guarded_patch/baselines_clean'/name,root/'baselines_clean'/name)
out=base/'guarded_release';out.mkdir(exist_ok=False)
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=os.pathsep.join((
 str(root),str(root/'research/zhang_xue/src'),str(root/'baselines/matd3_masac/src'))))
start=time.monotonic()
with (out/'train8.log').open('w') as log:
 rc=subprocess.call(['/root/uav-v421-venv/bin/python','scripts/v421_train_only_utd4.py',
  '--algo','matd3','--outer-steps','8','--device','cuda:0','--pre-tanh-reg','.001',
  '--checkpoint-dir',str(out/'short_train'),'--compress-logs'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
if rc:raise RuntimeError('Guarded current-source train failed; inspect train8.log')
import torch
def load(folder):
 files=list(folder.glob('*_policy_optimizer.pt'))
 assert len(files)==1,files
 return torch.load(files[0],map_location='cpu',weights_only=False)
before=load(base/'release4000/short_train');after=load(out/'short_train')
different=[]
def compare(a,b,path=''):
 if isinstance(a,torch.Tensor):
  if not isinstance(b,torch.Tensor) or a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b):
   different.append(path)
 elif isinstance(a,dict):
  if not isinstance(b,dict) or a.keys()!=b.keys():different.append(path+'/keys');return
  for key in a:compare(a[key],b[key],path+'/'+str(key))
 elif isinstance(a,(tuple,list)):
  if type(a)!=type(b) or len(a)!=len(b):different.append(path+'/length');return
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
 elif a!=b:different.append(path)
compare(before,after)
result=dict(status='PASS' if not different else 'FAIL',envs=1024,replay_capacity=1000448,
 boundary_capacity=1000448,steps=8,utd=4,batch_size=2048,contact_rule='v421_closed',
 exact_model_optimizer_configuration=not different,mismatches=different,
 elapsed_s=time.monotonic()-start,not_full_environment_rng_or_horizon_equivalence=True)
(out/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
assert not different,different
