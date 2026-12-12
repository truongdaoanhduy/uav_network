"""Run independent configurations sequentially, with per-run exit evidence."""
import argparse,json,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--dataset',required=True); p.add_argument('--outdir',required=True)
p.add_argument('--device',default='cuda:0'); a=p.parse_args()
out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True); records=[]
configs=[]
for seed in [44,45,46]:
 for w in [0,.001,.01,.1,1]:
  configs.append((f'seed{seed}_l2_{w:g}',seed,w,[]))
for label,extra in [('frozen_actor',['--actor-lr','0']),('actor_lr_3e5',['--actor-lr','0.00003']),('reward_scale_001',['--reward-scale','0.01']),('frozen_critic',['--critic-lr','0'])]:
 configs.append(('seed44_'+label,44,0,extra))
for label,seed,w,extra in configs:
 command=[sys.executable,'-u','audit/v396_matd3_followup/measure_matd3.py','--mode','offline','--device',a.device,'--dataset',a.dataset,'--data-origin','real_neighbor82_cpu_warp_seed44_random_actions','--seed',str(seed),'--weight',str(w),'--updates','200','--every','20','--out',str(out/(label+'.json'))]+extra
 start=time.time()
 with (out/(label+'.log')).open('w') as f: r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
 record=dict(label=label,command=command,exit_code=r.returncode,wall_s=time.time()-start)
 if r.returncode==0:
  d=json.loads((out/(label+'.json')).read_text()); t=d['trajectory']
  record.update(final_sat=t[-1]['tanh099_pct_active'],peak_sat=max(x['tanh099_pct_active'] or 0 for x in t),final_derivative=t[-1]['derivative_mean_active'],z_max=t[-1]['abs_z_max'])
 records.append(record); (out/'index.json').write_text(json.dumps(records,indent=2)+'\n')
 print(json.dumps(record),flush=True)
 if r.returncode: sys.exit(r.returncode)
