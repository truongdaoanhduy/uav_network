"""Exclusive serial GPU follow-up queue; preserve failed orchestration evidence."""
from pathlib import Path
import json,os,subprocess,time
BASE=Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
while True:
    p=Path('/proc/7779/cmdline')
    if not p.exists() or b'v422_cuda_mac_probe.py' not in p.read_bytes():break
    time.sleep(2)
result=BASE/'v422_cuda_mac_result.json'
assert result.is_file() and json.loads(result.read_text())['status']=='PASS','CUDA MAC probe did not pass'
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
cases=[
 ('recover_team_val',Path('/root/uav-v421-pre-tanh-study'),
  ['/root/uav-v421-venv/bin/python',str(BASE/'recover_pre_tanh_team_val.py')]),
 ('v422_mac_pilot64',Path('/root/uav-v422-no-route-study'),
  ['/root/uav-v421-venv/bin/python','scripts/experiments/v422_no_route_trials.py',
   '--checkpoint',str(BASE/'pre_tanh_pilot64/agent_mean/none/learner.pt'),
   '--checkpoint',str(BASE/'pre_tanh_pilot64/team_mean/none/learner.pt'),
   '--config',str(BASE/'v422_mac_pilot.yaml'),
   '--output',str(BASE/'v422_mac_pilot64'),'--device','cuda:0'])]
progress=[]
for name,root,command in cases:
    env['PYTHONPATH']=str(root)+':'+str(root/'research/zhang_xue/src')
    started=time.monotonic()
    with (BASE/(name+'.log')).open('x') as log:
        code=subprocess.run(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    progress.append(dict(case=name,exit_code=code,elapsed_s=time.monotonic()-started))
    (BASE/'exclusive_gpu_followup_status.json').write_text(json.dumps(progress,indent=2)+'\n')
    print(json.dumps(progress[-1]),flush=True)
    if code:raise RuntimeError(name+' failed; inspect retained log')
