"""Owner-authorized GPU gate: keep saved norm learner, then verify exact Eval4000."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
ROOT=Path('/root/uav-v421-pool4000')
OUT=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_pipeline')
OUT.mkdir(exist_ok=False)
PY='/root/uav-v421-venv/bin/python'
ENV=os.environ.copy()
ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join((str(ROOT),
    str(ROOT/'research/zhang_xue/src'),str(ROOT/'baselines/matd3_masac/src'),str(ROOT/'third_party/UavNetSim'))))
progress=[]
def save():
    (OUT/'PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n')
def run(name,command,env=None):
    start=time.monotonic()
    with (OUT/(name+'.log')).open('w') as log:
        rc=subprocess.call(command,cwd=ROOT,env=env or ENV,stdout=log,stderr=subprocess.STDOUT)
    row=dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start);progress.append(row);save()
    print(json.dumps(row),flush=True)
    if rc:raise RuntimeError(name+' failed; see '+str(OUT/(name+'.log')))
cpu=ENV.copy();cpu['CUDA_VISIBLE_DEVICES']=''
run('noavx_current_source',['/root/warp-noavx-v421-repro/venv/bin/python','-m','pytest','-q',
    'tests/test_v421_runtime_fault_guards.py','tests/test_v421_independent_seed_bank.py',
    'tests/test_v421_eval_seed_protocol.py','tests/test_v421_episode_summary.py',
    'tests/test_v421_hidden_norm.py','tests/test_v421_normalizer_statistics.py',
    'tests/test_v421_live_confirmation_reward.py','--junitxml='+str(OUT/'noavx.xml')],cpu)
# The older trial has no full-session resume; wait for its saved final learner
# before releasing its GPU. Its pending deterministic Val100 can be replayed.
norm=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217/norm_cuda_1000')
checkpoint=norm/'layernorm/learner.pt'
verify_code='import torch,sys; d=torch.load(sys.argv[1],map_location="cpu",weights_only=False); assert isinstance(d,dict)'
deadline=time.monotonic()+5400
while True:
    process=Path('/proc/1514/cmdline')
    if not process.exists():break
    if checkpoint.is_file() and not (norm/'layernorm/complete.json').exists():
        p=subprocess.run([PY,'-c',verify_code,str(checkpoint)],env=ENV,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if p.returncode==0:
            command=process.read_bytes().replace(b'\0',b' ').decode()
            if 'v421_hidden_norm_trials.py' not in command or str(norm) not in command:
                raise RuntimeError('Old norm PID identity changed; refusing to signal')
            os.kill(1514,signal.SIGTERM)
            progress.append(dict(stage='norm_gpu_yield',learner_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                reason='LayerNorm training completed; replay pending deterministic validation after Eval4000',
                interrupted_pid=1514));save()
            break
    if time.monotonic()>deadline:raise TimeoutError('Waiting for saved LayerNorm learner exceeded 90 minutes')
    time.sleep(5)
while Path('/proc/1514/cmdline').exists() and Path('/proc/1514/cmdline').read_bytes():time.sleep(1)
# The small train creates fresh immutable actors with the exact current source.
# This is a pipeline diagnostic, not a converged trained policy.
train=OUT/'short_train'
run('short_train8',[PY,'scripts/v419_train_only_utd4.py','--algo','matd3','--outer-steps','8',
    '--device','cuda:0','--checkpoint-dir',str(train),'--pre-tanh-reg','.001','--compress-logs'])
run('eval4000_test1000',[PY,'scripts/v419_deferred_val100_test1000.py','--bank-dir',str(train/'actor_bank'),
    '--output-dir',str(OUT/'deferred'),'--device','cuda:0','--eval-backend','pool4000','--gpu-devices','0'])
# Resume validation for the already saved LayerNorm. Use the original source
# and legacy map bank, as none and BatchNorm did, keeping this comparison paired.
run('layernorm_pending_validation',[PY,str(OUT.parent/'resume_layernorm_validation.py')])
run('rmsnorm_remaining_trial',[PY,'/root/uav-v421-current/scripts/experiments/v421_hidden_norm_trials.py',
    '--output',str(OUT/'rmsnorm_remaining'),'--norms','rmsnorm','--device','cuda:0',
    '--num-envs','32','--batch-size','256','--replay-capacity','65536','--outer-steps','1000',
    '--horizon','1000','--eval-episodes','100'],{**ENV,'PYTHONPATH':os.pathsep.join((
        '/root/uav-v421-current','/root/uav-v421-current/research/zhang_xue/src'))})
progress.append(dict(stage='COMPLETE',note='Short training pipeline diagnostics; not a full learning experiment'));save()
