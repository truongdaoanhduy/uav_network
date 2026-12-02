#!/usr/bin/env python3
"""Paired 100 heldout V157 worlds, same seed, original task reward, V216 scaled policies."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
NEW=Path('/workspace/v216_evidence')
PAST=Path('/workspace/v215_evidence')
V214=Path('/workspace/v214_evidence')
JOBS=[
 ('matd3_centered_T200','matd3',NEW/'matd3_semantic_centered_T240_corrected/actors/actor_step00000200.pt'),
 ('matd3_minmax_T200','matd3',NEW/'matd3_semantic_minmax_T240_corrected/actors/actor_step00000200.pt'),
 ('matd3_centered_T1000','matd3',NEW/'matd3_semantic_centered_T1000_corrected/actors/actor_step00001000.pt'),
 ('matd3_minmax_T1000','matd3',NEW/'matd3_semantic_minmax_T1000_corrected/actors/actor_step00001000.pt'),
 ('masac_centered_T200','masac',NEW/'masac_semantic_centered_T240_corrected/actors/actor_step00000200.pt'),
]
def main():
    missing=[str(p) for _,_,p in JOBS if not p.exists()]
    if missing: raise FileNotFoundError("Incomplete checkpoints: "+str(missing))
    results=[]
    for name,alg,path in JOBS:
        out=NEW/f'val100_{name}.json'
        if out.exists():raise FileExistsError(out)
        cmd=[sys.executable,str(ROOT/'scripts/gpu/v209_paired_val100_one.py'),
             '--checkpoint',str(path),'--output',str(out),'--algorithm',alg,'--seed','144044']
        env=dict(os.environ)
        env.update(WANDB_MODE='disabled',UAV_V215_DISK_MODE='0',UAV_V215_DISK_PENALTY_WEIGHT='0',
                   PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
        print('RUN_VAL100',name,flush=True)
        t0=time.monotonic()
        with (NEW/f'val100_{name}.console.log').open('w') as f:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode!=0:raise RuntimeError(name+" "+(NEW/f'val100_{name}.console.log').read_text()[-2400:])
        d=json.loads(out.read_text())
        assert d['val100_completed'] and d['episodes']==100 and d['eval_seed']==144044
        result=dict(name=name,algo=alg,checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    return_mean=d['metrics_mean']['return'],delivery_pct=d['metrics_mean']['gcs_delivery_pct'],
                    coverage_pct=d['metrics_mean']['team_coverage_pct'],
                    discovery_pct=d['metrics_mean'].get('local_target_discovery_pct'),
                    val100_episodes=100,eval_seed=144044,elapsed_sec=time.monotonic()-t0)
        results.append(result)
        (NEW/'V216_VAL100_COMPLETE_SUMMARY.json').write_text(json.dumps(results,indent=2)+'\n')
        print('PASS',name,'return',result['return_mean'],'delivery',result['delivery_pct'],'coverage',result['coverage_pct'],flush=True)
    print('V216_5_VAL100_COMPLETE',len(results))
if __name__=='__main__':main()
