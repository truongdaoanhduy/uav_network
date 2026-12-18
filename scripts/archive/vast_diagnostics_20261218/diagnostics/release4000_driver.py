"""Fresh matched-source train, full Eval4000, best-only Test1000, remaining paired RMSNorm."""
from pathlib import Path
import subprocess,os,json,time
ROOT=Path('/root/uav-v421-release4000')
BASE=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
OUT=BASE/'release4000';OUT.mkdir(exist_ok=False)
PY='/root/uav-v421-venv/bin/python'
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
 PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src'))))
rows=[]
def run(name,command,root=ROOT,overrides=None):
 start=time.monotonic()
 with (OUT/(name+'.log')).open('x') as log:
  rc=subprocess.call(command,cwd=root,env={**env,**(overrides or {})},stdout=log,stderr=subprocess.STDOUT)
 rows.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
 (OUT/'PROGRESS.json').write_text(json.dumps(rows,indent=2)+'\n')
 print(json.dumps(rows[-1]),flush=True)
 if rc:raise RuntimeError(name+' failed; see retained evidence')
run('fresh_v421_train8',[PY,'scripts/v421_train_only_utd4.py','--algo','matd3','--outer-steps','8',
 '--device','cuda:0','--pre-tanh-reg','.001','--checkpoint-dir',str(OUT/'short_train'),'--compress-logs'])
run('full4000_active',[PY,str(BASE/'release4000_full_worker.py')])
run('best_only_test1000',[PY,'scripts/v419_deferred_val100_test1000.py',
 '--bank-dir',str(OUT/'short_train/actor_bank'),'--output-dir',str(OUT/'deferred'),
 '--device','cuda:0','--eval-backend','pool4000','--gpu-devices','0'])
# Keep the original frozen learning source and legacy validation bank for this paired ablation.
old=Path('/root/uav-v421-current')
run('rmsnorm1000_val100',[PY,'scripts/experiments/v421_hidden_norm_trials.py',
 '--output',str(BASE/'norm_rmsnorm_after_primary'),'--norms','rmsnorm','--device','cuda:0',
 '--num-envs','32','--batch-size','256','--replay-capacity','65536',
 '--outer-steps','1000','--horizon','1000','--eval-episodes','100'],root=old,
 overrides={'PYTHONPATH':os.pathsep.join((str(old),str(old/'research/zhang_xue/src')))})
