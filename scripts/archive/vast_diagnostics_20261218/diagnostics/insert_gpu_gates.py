"""Finish inserted GPU gates, then always release the paused orchestration process."""
from pathlib import Path
import json,os,signal,subprocess,time
BASE=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
driver=5607
def own_driver():
    try:return b'/root/V421_ROOTCAUSE_EVIDENCE_20261217/pool4000_retry_driver.py' in Path('/proc',str(driver),'cmdline').read_bytes().split(b'\0')
    except OSError:return False
children=[int(x) for x in Path('/proc',str(driver),'task',str(driver),'children').read_text().split()]
assert len(children)==1,children
child=children[0];progress=[]
def run(name,command,cwd):
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=cwd+':'+cwd+'/research/zhang_xue/src:'+cwd+'/baselines/matd3_masac/src',
        WARP_CACHE_PATH=str(BASE/'pool4000_pipeline/deferred/pool4000/kernel_cache/gpu00_8d9ffb6f2956cfe8'))
    start=time.monotonic()
    with (BASE/(name+'.log')).open('w') as log:rc=subprocess.call(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
    progress.append(dict(stage=name,exit_code=rc,wall_s=time.monotonic()-start))
    (BASE/'inserted_gpu_gates.json').write_text(json.dumps(progress,indent=2)+'\n')
    print(json.dumps(progress[-1]),flush=True)
    if rc:raise RuntimeError(name+' failed')
try:
    deadline=time.monotonic()+14400
    while True:
        status=Path('/proc',str(child),'stat')
        exited=not status.exists() or status.read_text().split()[2]=='Z'
        if exited:
            done=BASE/'pool4000_pipeline/deferred/complete.json'
            if not done.exists() or json.loads(done.read_text()).get('status')!='COMPLETE':
                raise RuntimeError('Eval/Test child failed; read retained diagnostics before another run')
            break
        if time.monotonic()>deadline:raise TimeoutError('Eval/Test child exceeded four hours')
        time.sleep(5)
    run('stress4000_all_active',['/root/uav-v421-venv/bin/python',str(BASE/'stress4000_all_active.py')],'/root/uav-v421-pool4000')
    run('closed_contact_cuda',['/root/uav-v421-venv/bin/python',str(BASE/'closed_contact_cuda_gate.py')],'/root/uav-v421-contact')
    run('closed_contact_cuda_tiny_train',['/root/uav-v421-venv/bin/python','scripts/experiments/v421_hidden_norm_trials.py',
        '--output',str(BASE/'closed_contact_cuda_tiny'),'--device','cuda:0','--norms','none','--outer-steps','6',
        '--num-envs','2','--batch-size','4','--replay-capacity','32','--horizon','2','--log-interval','2',
        '--eval-episodes','2','--contact-config','configs/experiments/v421_closed_contact.yaml'],'/root/uav-v421-contact')
finally:
    if own_driver():os.kill(driver,signal.SIGCONT)
    print('Released original norm orchestration driver',flush=True)
