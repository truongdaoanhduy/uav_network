"""Emit four VERIFIED V202 pilot plans; never starts paid training.

The planner only runs the original launcher ``parse_args`` and ``plan`` functions.
The parameter-sharing flag is the sole actor-architecture treatment variable.
"""
from __future__ import annotations
import argparse,json,shlex,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v176_deferred_launch import parse_args,plan
from scripts.gpu.v202_budget_matrix import rows


def create_plans(mode,episodes,out):
    configurations={x['system']:x for x in rows(episodes)}
    if mode not in configurations:raise ValueError(f'Unknown mode: {mode}')
    conf=configurations[mode]
    shared_args=['--gpu-mode',('dual' if conf['cards']==2 else 'single'),
                 '--v196-fast-t4-profile','--v196-batched-critics',
                 '--v200-flex-baseline',
                 '--v200-replay-capacity',str(conf['replay']),
                 '--v200-updates-per-step',str(conf['updates']),
                 '--v200-snapshot-stride',str(conf['snapshot_stride_vector_steps']),
                 '--episodes',str(episodes),'--envs',str(conf['envs']),
                 '--batch-size',str(conf['batch']),
                 '--replay-backend','cuda_compact_'+conf['dtype'],
                 '--fp32-matmul-precision','highest',
                 '--seed','44']
    if conf['cards']==1 and conf['per_card_gib']<=12:
        shared_args.append('--v197-vast-1gpu')
    records=[]
    for algorithm in ('matd3','masac'):
        for shared in (False,True):
            name=f'{algorithm}_{"shared" if shared else "independent"}'
            opts=['--algorithm',algorithm,*shared_args,
                  *(['--parameter-sharing'] if shared else ['--v199-independent-bmm'])]
            args=parse_args(opts)
            dest=out/name
            raw=plan(args,algorithm,dest,name)
            cmd=raw['training_command']
            for expected in ('--replay-backend','--envs','--batch-size','--updates-per-step','--deferred-actor-every-vector-steps'):
                if expected not in cmd:raise RuntimeError('Missing real CLI flag '+expected)
            entry={'name':name,'algorithm':algorithm,'shared_actor':shared,
                   'user_launcher_command':['python','scripts/gpu/v176_deferred_launch.py',*opts],
                   'launcher_command_str':shlex.join(['python','scripts/gpu/v176_deferred_launch.py',*opts]),
                   'real_training_command_without_execute':cmd,
                   'note':'Launcher dry-plan only. Add --execute to user_launcher_command after verifying hardware/credentials.'}
            records.append(entry)
    return {'mode':mode,'episodes':episodes,'profile':conf,'four_runs':records,
            'disclaimer':'NO TRAINING executed. Use --execute separately for each case; live Kaggle T4 2-GPU peak VRAM not verified.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',required=True,choices=[x['system'] for x in rows(11000)])
    p.add_argument('--episodes',type=int,choices=(11000,20000),default=11000)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();output=a.output.resolve()
    x=create_plans(a.mode,a.episodes,output.parent/a.mode.lower())
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
    print('WROTE',output,'RUNS',len(x['four_runs']))
    for item in x['four_runs']:
        print('\n#',item['name'],'(dry run, NO GPU job)\n'+item['launcher_command_str'])

if __name__=='__main__':main()
