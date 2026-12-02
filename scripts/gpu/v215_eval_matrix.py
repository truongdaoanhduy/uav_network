#!/usr/bin/env python3
"""V215 100-world paired held-out eval, scenario-standardized reward for penalty.

Val100 never reuses training seed44; use V157 exact seed144044.
For reward-penalty-trained actors, EVALUATE with w=0 so return is the
original task objective, comparable to untouched V157 baseline. It is
not a claim that the learned policy trained in the original MDP.
"""
from __future__ import annotations
import os,sys,json,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EVID=Path('/workspace/v215_evidence')
V214=Path('/workspace/v214_evidence')
JOBS=[
  # Matched 1000 vector steps: each has 1024 completed episodes
  ('control_matd3_t1000', 'matd3',0, EVID/'control_matd3_1000/actors/actor_step00001000.pt'),
  ('penalty_trained_matd3_t1000', 'matd3',0,EVID/'penalty_l2_matd3_1000/actors/actor_step00001000.pt'),
  ('elliptical_matd3_t1000','matd3',1,EVID/'elliptical_matd3_1000/actors/actor_step00001000.pt'),
  # Same T200 learner checkpoint budget
  ('control_matd3_t200','matd3',0,EVID/'control_matd3_legacy240/actors/actor_step00000200.pt'),
  ('elliptical_matd3_t200','matd3',1,EVID/'elliptical_matd3_240/actors/actor_step00000200.pt'),
  ('gauge_matd3_t200','matd3',2,EVID/'gauge_matd3_240/actors/actor_step00000200.pt'),
  ('penalty_trained_matd3_t200','matd3',0,EVID/'penalty_l2_matd3_240/actors/actor_step00000200.pt'),
  ('control_masac_t200','masac',0,V214/'masac_vanilla_live_critic_shield/actors/actor_step00000200.pt'),
  ('elliptical_masac_t200','masac',1,EVID/'elliptical_masac_240/actors/actor_step00000200.pt'),
]
def main():
    assert all(j[3].exists() for j in JOBS)
    summary=[]
    for name,alg,mode,checkpoint in JOBS:
        dest=EVID/('paired_val100_'+name+'.json')
        if dest.exists(): raise FileExistsError('No overwrite '+str(dest))
        env=dict(os.environ)
        env.update(WANDB_MODE='disabled',UAV_V215_DISK_MODE=str(mode),UAV_V215_DISK_PENALTY_WEIGHT='0',
                   PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src'))
        cmd=[sys.executable,str(ROOT/'scripts/gpu/v209_paired_val100_one.py'),
             '--checkpoint',str(checkpoint),'--output',str(dest),'--algorithm',alg,
             '--seed','144044']
        print('RUN_VAL100',name,'mode',mode,flush=True)
        start=time.monotonic()
        with (EVID/('paired_val100_'+name+'.console.log')).open('w') as f:
            rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc!=0 or not dest.exists():
            raise RuntimeError(f'{name} FAILED val100 code {rc}: '+(EVID/('paired_val100_'+name+'.console.log')).read_text()[-2400:])
        d=json.loads(dest.read_text())
        assert d['val100_completed'] and d['episodes']==100 and d['eval_seed']==144044
        m=d['metrics_mean']
        v={'name':name,'algorithm':alg,'decoder_mode':mode,'reward_penalty_weight_during_evaluation':0,
           'training_checkpoint':str(checkpoint),'eval_seed':144044,'n_worlds':100,
           'elapsed_sec':time.monotonic()-start,'return_mean':m.get('return'),'delivery_pct':m.get('gcs_delivery_pct'),
           'coverage_pct':m.get('team_coverage_pct'),'metrics_mean':m}
        summary.append(v)
        (EVID/'V215_VAL100_PAIRED_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('PASS_VAL100',name,'return',v['return_mean'],'delivery',v['delivery_pct'],'coverage',v['coverage_pct'],flush=True)
    print('ALL_PAIRED_VAL100_DONE',len(summary),flush=True)

if __name__=='__main__':main()
