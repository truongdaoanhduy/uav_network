"""Serialize GPU gates after existing paired norm continuation, without duplicate jobs."""
from pathlib import Path
import subprocess,time,os,json
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while Path('/proc/6063/cmdline').exists() and Path('/proc/6063/cmdline').read_bytes():
 time.sleep(5)
progress=json.loads((base/'norm_continuation_progress.json').read_text())
if len(progress)!=2 or any(r['exit_code'] for r in progress):
 raise RuntimeError('Norm continuation did not complete; inspect its evidence before next GPU gate')
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
rows=[]
for name,script in [('lossless_replay_gpu','replay_full_boundary_gpu_probe.py'),
                    ('full4000_active_rollout','full4000_active_rollout.py')]:
 start=time.monotonic()
 with (base/(name+'.log')).open('x') as log:
  rc=subprocess.call(['/root/uav-v421-venv/bin/python',str(base/script)],
      cwd='/root/uav-v421-4000-lossless',env=env,stdout=log,stderr=subprocess.STDOUT)
 rows.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (base/'lossless_full4000_progress.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed; inspect evidence')
