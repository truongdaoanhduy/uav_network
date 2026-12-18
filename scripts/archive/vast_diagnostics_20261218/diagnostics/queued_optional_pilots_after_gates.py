"""Owner-authorized isolated V421 optional-feature pilots; never select a policy by Test."""
from pathlib import Path
import json,os,subprocess,time
BASE=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while True:
 p=Path('/proc/6550/cmdline')
 if not p.exists() or b'verify_guarded_main_after_gates.py' not in p.read_bytes():break
 time.sleep(5)
result=BASE/'guarded_release/RESULT.json'
if not result.exists() or json.loads(result.read_text()).get('status')!='PASS':
 raise RuntimeError('Guarded release gate did not pass; optional pilots were not started')
ROOT=Path('/root/uav-v421-release4000')
OUT=BASE/'optional_pilots_closed_contact64';OUT.mkdir(exist_ok=False)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT)+':'+str(ROOT/'research/zhang_xue/src'))
cases=[('control',[]),('obs_only',['--obs-normalization']),('reward_only',['--reward-normalization']),('obs_reward',['--obs-normalization','--reward-normalization']),('live_confirmation_only',['--ds-reward','live_delta_v421'])]
records=[]
protocol=dict(schema='V421_OPTIONAL_FEATURE_CUDA_PILOT_1',seed=44,envs=32,outer_steps=64,horizon=64,batch_size=256,utd=4,replay_capacity=65536,validation_episodes=4,contact_rule='v421_closed',purpose='Finite real learning and integration only; not convergence or superiority evidence',test1000_used=False)
(OUT/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
for name,flags in cases:
 command=['/root/uav-v421-venv/bin/python','scripts/experiments/v421_hidden_norm_trials.py','--output',str(OUT/name),'--norms','none','--device','cuda:0','--num-envs','32','--batch-size','256','--replay-capacity','65536','--outer-steps','64','--horizon','64','--eval-episodes','4','--log-interval','16','--contact-config','configs/experiments/v421_closed_contact.yaml',*flags]
 started=time.monotonic()
 with (OUT/(name+'.log')).open('x') as log:code=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
 row=dict(case=name,flags=flags,exit_code=code,elapsed_s=time.monotonic()-started)
 if code==0:
  d=json.loads((OUT/name/'none/complete.json').read_text())
  assert d['status']=='COMPLETE' and d['outer_steps']==64 and d['validation']['eval_overflow']==0
  assert d['contact_contract']['version']=='V421_CLOSED_CONTACT_1'
  row.update(initial_actor_linear_sha256=d['initial_actor_linear_sha256'],initial_observation_sha256=d['initial_observation_sha256'],updates=d['updates'])
 records.append(row);(OUT/'PROGRESS.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(row),flush=True)
 if code:raise RuntimeError(name+' pilot failed; retained log identifies the stage')
assert len({r['initial_actor_linear_sha256'] for r in records})==1
assert len({r['initial_observation_sha256'] for r in records})==1
(OUT/'SUMMARY.json').write_text(json.dumps(dict(status='PASS',protocol=protocol,cases=records),indent=2)+'\n')
