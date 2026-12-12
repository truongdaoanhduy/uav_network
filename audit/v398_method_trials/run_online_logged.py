"""Bounded one-case World trial with durable log and completion receipt."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--world-device',default='cpu')
    p.add_argument('--outer-steps',type=int,default=1032)
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--prefix',type=Path,required=True)
    p.add_argument('--budget-s',type=float,default=1200)
    p.add_argument('--experimental-cpu-no-avx',action='store_true')
    p.add_argument('--warp-cache-dir')
    a=p.parse_args()
    out=a.prefix.with_suffix('.json');log=a.prefix.with_suffix('.log')
    receipt=Path(str(a.prefix)+'_RECEIPT.json')
    if any(f.exists() for f in (out,log,receipt)):
        raise FileExistsError('Refusing to overwrite evidence')
    log.parent.mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable,'-u','-m','audit.v398_method_trials.run_online','--case',a.case,
         '--device',a.device,'--world-device',a.world_device,'--outer-steps',str(a.outer_steps),
         '--seed',str(a.seed),'--out',str(out)]
    if a.experimental_cpu_no_avx:
        cmd.append('--experimental-cpu-no-avx')
    if a.warp_cache_dir:
        cmd.extend(['--warp-cache-dir',a.warp_cache_dir])
    started=datetime.now(timezone.utc).isoformat();t=time.perf_counter()
    with log.open('x') as f:
        try:
            r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=a.budget_s)
            code=r.returncode;timed_out=False
        except subprocess.TimeoutExpired:
            code=124;timed_out=True
    record=dict(schema='V398_SINGLE_ONLINE_RECEIPT',command=cmd,cwd=str(Path.cwd()),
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
