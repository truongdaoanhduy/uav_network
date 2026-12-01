"""V207 20k paired Val100 plan, vanilla versus actor-only BatchNorm ablation."""
from __future__ import annotations
import argparse,json,shlex,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v206_fourway_fp32_val100_plan import HARDWARE,build

def plan(hardware='kaggle_2xt4',architecture='batchnorm',episodes=20000,seed=44,output_dir=None):
    if architecture not in ('batchnorm','vanilla'):raise ValueError('architecture')
    cfg=build(hardware=hardware,episodes=episodes,seed=seed,destination=output_dir,validation_episodes=100)
    cfg['version']='V207_20K_FP32_VAL100_BN_EXPERIMENT' if architecture=='batchnorm' else 'V207_20K_FP32_VAL100_VANILLA'
    cfg['actor_architecture']=architecture
    cfg['algorithm_changes']=architecture=='batchnorm'
    cfg['experimental_batchnorm_actor_only']=architecture=='batchnorm'
    cfg['batchnorm_in_critics']=False
    cfg['episodes']=episodes
    for job in cfg['runs']:
        if architecture=='batchnorm':
            job['launcher_dryrun_shell']+=' --v207-actor-batchnorm'
            job['worker_command_from_actual_parser'].append('--v207-actor-batchnorm')
    return cfg

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',choices=HARDWARE,default='kaggle_2xt4')
    parser.add_argument('--architecture',choices=('batchnorm','vanilla'),default='batchnorm')
    parser.add_argument('--episodes',type=int,choices=(11000,20000),default=20000)
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    out=args.output or ROOT/'reports/v207_plan'/f'{args.hardware}_{args.architecture}_{args.episodes}.json'
    cfg=plan(hardware=args.hardware,architecture=args.architecture,episodes=args.episodes,output_dir=out.parent)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
    print('PLAN',out,'20k default, Val100, FP32 U4, BN separate from vanilla')
    for j in cfg['runs']:print(j['name'],j['launcher_dryrun_shell'])
if __name__=='__main__':main()
