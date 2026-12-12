"""Bounded real CPU World full-session resume check (not a convergence run)."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def compare(x,y,path='root'):
    if isinstance(x,torch.Tensor):
        assert torch.equal(x,y),path
    elif isinstance(x,np.ndarray):
        assert np.array_equal(x,y),path
    elif isinstance(x,dict):
        assert x.keys()==y.keys(),path
        for k in x:compare(x[k],y[k],path+'.'+str(k))
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y),path
        for i,(a,b) in enumerate(zip(x,y)):compare(a,b,path+f'[{i}]')
    else:assert x==y,path


def run(out):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    base=['--mode','single_gpu','--algo','fast_matd3_simbav2','--q1-preset','v399_stable',
        '--learner-device','cpu','--world-device','cpu','--num-envs','2','--batch-size','8',
        '--replay-steps-per-env','8','--boundary-capacity','32','--warmup-outer-steps','1',
        '--utd','1','--horizon','5','--eval-interval','0','--eval-envs','0',
        '--critic-warmup-updates','4','--deterministic','--save-full-checkpoint','--use-warp-world']
    tag='fast_matd3_simbav2_seed44_E2_T8_cpu_full_session.pt';rows=[]
    for name,steps,resume in [('continuous',14,None),('part1',7,None),('resumed',14,out/'part1'/tag)]:
        argv=base+['--outer-steps',str(steps),'--checkpoint-dir',str(out/name)]
        if resume:argv+=['--resume-from',str(resume)]
        args=runner.build_parser().parse_args(argv)
        with (out/f'{name}.log').open('x') as f,redirect_stdout(f),redirect_stderr(f):
            summary=runner.run_training_process(args,train_device_str='cpu',seed=44)
        rows.append(dict(name=name,argv=argv,summary=summary.__dict__))
    a=torch.load(out/'continuous'/tag,map_location='cpu',weights_only=False)
    b=torch.load(out/'resumed'/tag,map_location='cpu',weights_only=False)
    fields=['agent_state','obs','env_state','rng_states','step','total_updates']
    for key in fields:compare(a[key],b[key],key)
    assert a['agent_state']['update_steps']>4
    report=dict(schema='V399R1_REAL_CPU_WORLD_RESUME',status='PASS',compared_fields=fields,
        note='14 uninterrupted vs 7 + resume to14; warmup overridden to4; unused replay storage not byte-compared. No GPU or convergence claim.',
        runs=rows,checkpoints=[dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.glob('*/*_full_session.pt')])
    (out/'REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);run(p.parse_args().out)
