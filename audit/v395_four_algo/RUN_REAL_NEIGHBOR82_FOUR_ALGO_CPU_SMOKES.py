"""Reproduce 4 actual (non-synthetic) Neighbor82 Warp CPU learner runs sequentially.

Not a large-scale convergence experiment or GPU parity oracle.
"""
import subprocess,sys,json
from pathlib import Path
R=Path('audit/v395_four_algo/evidence');R.mkdir(exist_ok=True,parents=True)
common=[sys.executable,'baselines_clean/unified_e2e_train_eval_2xt4.py',
 '--use-warp-world','--mode','single_gpu','--device','cpu',
 '--num-envs','2','--replay-steps-per-env','20','--batch-size','4',
 '--outer-steps','8','--warmup-outer-steps','2','--utd','1',
 '--horizon','12','--eval-envs','1','--eval-horizon','12',
 '--eval-tail-silent-steps','4','--eval-interval','8',
 '--log-interval','8','--seed','44']
res={}
for alg in ('matd3','masac','fast_matd3_simbav2','flash_masac_dist'):
    proc=subprocess.run(common+['--algo',alg],text=True,capture_output=True,timeout=90)
    path=R/f'REAL_NEIGHBOR82_{alg}_E2_B4_T12_8STEPS_CPU.log'
    path.write_text('COMMAND: '+repr(common+['--algo',alg])+'\nEXIT_CODE: '+str(proc.returncode)+'\nSTDOUT:\n'+proc.stdout+'\nSTDERR:\n'+proc.stderr)
    record={'algo':alg,'exit_code':proc.returncode,'log':str(path)}
    if proc.returncode==0:
        i=proc.stdout.rfind('\n{')
        report=json.loads(proc.stdout[i:].strip())
        for k in ('device','num_envs','total_updates','total_env_steps','last_eval','env_sps'):
            record[k]=report.get(k)
    else:
        record['stderr_tail']=proc.stderr[-1800:]
    res[alg]=record
    print(json.dumps(record,ensure_ascii=False))
(R/'REAL_NEIGHBOR82_ALL_FOUR_CPU_SUMMARY.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
if not all(v['exit_code']==0 and v.get('total_updates',0)>0 for v in res.values()):
 raise SystemExit(1)
