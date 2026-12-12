"""Record a single CPU command without overwriting prior evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
p.add_argument('--name',required=True);p.add_argument('--timeout',type=int,default=1800)
p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
root=a.root.resolve();argv=a.command[1:] if a.command[:1]==['--'] else a.command
assert argv
out=root/'evidence';out.mkdir(exist_ok=True)
log=out/(a.name+'.log');receipt=out/(a.name+'_RECEIPT.json')
if log.exists() or receipt.exists():raise SystemExit('Evidence prefix exists; choose a fresh name')
files={}
for folder in ('src','tests','tools','configs'):
 for f in sorted((root/folder).rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts:
   files[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
env=os.environ.copy();env.update(PYTHONPATH=str(root/'src'),OMP_NUM_THREADS='2',
 MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONHASHSEED='44',CUDA_VISIBLE_DEVICES='')
r=dict(name=a.name,argv=argv,cwd=str(root),source_files=files,
 source_hash=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
 seed=44,scope='CPU only; one recorded command at a time',
 start_utc=datetime.now(timezone.utc).isoformat(),timeout_s=a.timeout)
receipt.write_text(json.dumps({**r,'status':'RUNNING'},indent=2)+'\n')
t=time.perf_counter();timed_out=False
with log.open('xb') as f:
 child=subprocess.Popen(argv,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 try:rc=child.wait(timeout=a.timeout)
 except subprocess.TimeoutExpired:
  timed_out=True;os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  rc=124
r.update(status='COMPLETED',exit_code=rc,timed_out=timed_out,
 elapsed_s=time.perf_counter()-t,end_utc=datetime.now(timezone.utc).isoformat(),
 log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
receipt.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({k:v for k,v in r.items() if k!='source_files'},indent=2))
raise SystemExit(rc)
