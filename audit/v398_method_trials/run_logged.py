"""Record a single subprocess run and its exit code; no method sweep."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',required=True)
    p.add_argument('--dataset',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--updates',type=int,default=1000)
    p.add_argument('--every',type=int,default=100)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--budget-s',type=float,default=1200)
    a=p.parse_args()
    out=a.prefix.with_suffix('.json');log=a.prefix.with_suffix('.log')
    receipt=Path(str(a.prefix)+'_RECEIPT.json')
    if any(f.exists() for f in (out,log,receipt)):
        raise FileExistsError('Refusing to overwrite previous trial evidence')
    log.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-u','-m','audit.v398_method_trials.run_one','--case',a.case,
         '--dataset',a.dataset,'--device',a.device,'--updates',str(a.updates),
         '--every',str(a.every),'--seed',str(a.seed),'--out',str(out)]
    started=datetime.now(timezone.utc).isoformat();t=time.perf_counter()
    with log.open('x') as f:
        try:
            r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=a.budget_s)
            code=r.returncode;timed_out=False
        except subprocess.TimeoutExpired:
            code=124;timed_out=True
    record=dict(schema='V398_SINGLE_METHOD_RECEIPT',command=cmd,cwd=str(Path.cwd()),
                started_at_utc=started,completed_at_utc=datetime.now(timezone.utc).isoformat(),
                exit_code=code,timed_out=timed_out,wall_s=time.perf_counter()-t,
                log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                result_sha256=hashlib.sha256(out.read_bytes()).hexdigest() if out.exists() else None,
                launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    receipt.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
    return code


if __name__=='__main__':
    raise SystemExit(main())
