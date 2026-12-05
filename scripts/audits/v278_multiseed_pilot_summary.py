"""Summarize short V278 pilot runs, avoiding misleading scene bootstrap across train seeds."""
from pathlib import Path
import json
import argparse

METRICS=('gcs_delivery_pct','team_coverage_pct','gcs_delivered_coverage_pct','return','false_confirmed_cells','safety_failed','full40_success')


def summarize(directory:Path,seeds=(44,45),algorithms=('masac','matd3')):
    runs=[];groups={}
    for alg in algorithms:
        for seed in seeds:
            for mode in ('full553','ds_lean353'):
                fp=directory/f'v278_pilot_{alg}_{mode}_s{seed}.json'
                d=json.loads(fp.read_text())
                assert d['actor_observation_dim']==(553 if mode=='full553' else 353), fp
                assert d['heldout_evaluation']['eval_seed']==10000+seed
                assert d['heldout_evaluation']['eval_episodes_requested']==8
                assert d['updates']==353
                assert d['integration_pass'] is True
                rr={'algorithm':alg,'seed':seed,'observation':mode,'updates':353,'heldout_episodes':8,'elapsed_seconds':d['elapsed_s']}
                for k in METRICS:
                    mm=d['heldout_evaluation']['metrics'][k]
                    assert mm['count']==8
                    rr[k]=mm['mean']
                runs.append(rr)
        pairs=[(next(r for r in runs if r['algorithm']==alg and r['seed']==s and r['observation']=='full553'),next(r for r in runs if r['algorithm']==alg and r['seed']==s and r['observation']=='ds_lean353')) for s in seeds]
        groups[alg]={'num_training_seeds':len(seeds),'all_episodes_per_policy':8*len(seeds),'paired_seed_differences_lean_minus_full':{
            k:{str(seed):p2[k]-p1[k] for seed,(p1,p2) in zip(seeds,pairs)} for k in METRICS},
            'warning':'Only two short independent training seeds, not convergence or a generalization interval'}
    return {'settings':{'envs':32,'steps':384,'learning_starts':1024,'batch':256,'replay':16384,'U':1,'FP32':True,'horizon':1000,'eval_seed_offset':10000,'external_obstacle_map_in_actor':False},'runs':runs,'by_algorithm':groups}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,default=Path('docs/V278_EVIDENCE'));a=p.parse_args()
    result=summarize(a.directory)
    path=a.directory/'V278_MULTISEED_PILOT_SUMMARY.json';path.write_text(json.dumps(result,indent=2)+'\n')
    for alg,details in result['by_algorithm'].items():
        print(alg,'DELIVERY',details['paired_seed_differences_lean_minus_full']['gcs_delivery_pct'],'COVERAGE',details['paired_seed_differences_lean_minus_full']['team_coverage_pct'])
