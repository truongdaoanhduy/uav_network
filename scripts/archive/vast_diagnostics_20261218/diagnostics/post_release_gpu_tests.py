"""Run CUDA-specific correctness gates after the serialized main workflow releases the GPU."""
from pathlib import Path
import os,subprocess,time,json
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while True:
 p=Path('/proc/6422/cmdline')
 if not p.exists() or b'release4000_driver.py' not in p.read_bytes():break
 time.sleep(5)
out=base/'post_release_gpu';out.mkdir(exist_ok=False)
root=Path('/root/uav-v421-release4000')
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(root)+':'+str(root/'research/zhang_xue/src'))
py='/root/uav-v421-venv/bin/python'
commands=[
 ('lossless_boundary',[py,'-m','pytest','-q','tests/test_v421_lossless_boundary_replay.py',
                       '--junitxml='+str(out/'lossless_boundary.xml')]),
 ('cuda_simulation',[py,'-m','pytest','-q','tests/test_v421_narrow_inject.py',
   'tests/test_v421_closed_contact.py','tests/test_v421_live_confirmation_reward.py',
   'tests/test_v421_runtime_fault_guards.py','-k','cuda',
   '--junitxml='+str(out/'cuda_simulation.xml')])]
rows=[]
for name,command in commands:
 start=time.monotonic()
 with (out/(name+'.log')).open('w') as log:
  rc=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 rows.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (out/'PROGRESS.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed; inspect evidence')
