"""Keep in-flight Val intact, run primary GPU gates, then resume remaining norm."""
from pathlib import Path
import subprocess,time,os,json,signal
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
rows=[]
def run(name,script,extra=None):
 start=time.monotonic()
 env=os.environ.copy()
 env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 if extra:env.update(extra)
 with (base/(name+'.log')).open('x') as log:
  rc=subprocess.call(['/root/uav-v421-venv/bin/python',str(base/script)],
    cwd='/root/uav-v421-4000-lossless',env=env,stdout=log,stderr=subprocess.STDOUT)
 rows.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (base/'primary_gpu_gate_progress.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed; inspect retained evidence')
try:
 while Path('/proc/6070/cmdline').exists() and Path('/proc/6070/cmdline').read_bytes():
  time.sleep(5)
 if not (base/'norm_cuda_1000/layernorm/complete.json').exists():
  raise RuntimeError('LayerNorm validation failed before primary GPU gate')
 for algo in ('matd3','masac'):
  run('lossless_replay_gpu_'+algo,'replay_full_boundary_gpu_probe.py',{'V421_PROBE_ALGO':algo})
 run('full4000_active_rollout','full4000_active_rollout.py')
finally:
 proc=Path('/proc/6064/cmdline')
 if proc.exists() and b'continue_norm_trials.py' in proc.read_bytes():
  os.kill(6064,signal.SIGCONT)
