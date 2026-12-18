import json,pathlib,subprocess,time
p=pathlib.Path('/root/V421_ROOTCAUSE_EVIDENCE_20261217')
root='/root/uav-v422-release2915269';python='/root/uav-v421-venv/bin/python'
commands=[
 ('guard_pre_tanh_cuda',[python,'scripts/experiments/v421_pre_tanh_reduction_trials.py','--config',str(p/'guard_cuda_tiny.json'),'--output',str(p/'guard_pre_tanh_cuda'),'--device','cuda:0']),
 ('guard_network_cuda',[python,'scripts/experiments/v422_no_route_trials.py','--checkpoint',str(p/'guard_pre_tanh_cuda/agent_mean/none/learner.pt'),'--config',str(p/'guard_network_cuda_tiny.json'),'--output',str(p/'guard_network_cuda'),'--device','cuda:0'])]
records=[]
for name,command in commands:
 start=time.monotonic()
 with (p/(name+'.log')).open('w') as f:
  code=subprocess.run(command,cwd=root,stdout=f,stderr=subprocess.STDOUT).returncode
 records.append(dict(name=name,exit_code=code,wall_s=time.monotonic()-start))
 (p/'release_guard_cuda_status.json').write_text(json.dumps(records,indent=2))
 print(json.dumps(records[-1]),flush=True)
 if code:raise SystemExit(code)
