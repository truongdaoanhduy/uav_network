"""Finish paired frozen-source validation and remaining norm; retain previous failed logs."""
from pathlib import Path
import os,subprocess,json,time
base=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
root=Path('/root/uav-v421-current')
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root)+':'+str(root/'research/zhang_xue/src'))
python='/root/uav-v421-venv/bin/python'
rows=[]
commands=[
 ('layernorm_val100',[python,str(base/'resume_layernorm_validation.py')]),
 ('rmsnorm1000_val100',[python,'scripts/experiments/v421_hidden_norm_trials.py',
 '--output',str(base/'norm_rmsnorm_continued'),'--norms','rmsnorm','--device','cuda:0',
 '--num-envs','32','--batch-size','256','--replay-capacity','65536',
 '--outer-steps','1000','--horizon','1000','--eval-episodes','100'])]
for name,command in commands:
 start=time.monotonic()
 with (base/(name+'_continued.log')).open('x') as log:
  rc=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
 rows.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (base/'norm_continuation_progress.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed')
