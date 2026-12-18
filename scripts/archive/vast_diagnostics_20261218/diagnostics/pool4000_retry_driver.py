"""Continue after the measured constructor failure, preserving all original evidence."""
from pathlib import Path
import os,sys,subprocess,json,time
ROOT=Path('/root/uav-v421-pool4000');PY='/root/uav-v421-venv/bin/python'
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_pipeline')
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
 PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src'))))
progress=[]
def run(name,command):
 start=time.monotonic()
 with (OUT/(name+'.log')).open('w') as log:rc=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 progress.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (OUT/'RETRY_PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n')
 print(json.dumps(progress[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed; see retained log')
run('eval4000_retry',[PY,'scripts/v419_deferred_val100_test1000.py','--bank-dir',str(OUT/'short_train/actor_bank'),
 '--output-dir',str(OUT/'deferred'),'--device','cuda:0','--eval-backend','pool4000','--gpu-devices','0'])
run('layernorm_validation_resumed',[PY,'/root/V421_ROOTCAUSE_EVIDENCE_20261217/resume_layernorm_validation.py'])
run('rmsnorm_remaining_trial',[PY,'/root/uav-v421-current/scripts/experiments/v421_hidden_norm_trials.py',
 '--output',str(OUT/'rmsnorm_remaining'),'--norms','rmsnorm','--device','cuda:0','--num-envs','32',
 '--batch-size','256','--replay-capacity','65536','--outer-steps','1000','--horizon','1000','--eval-episodes','100'])
