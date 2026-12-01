"""V211 fair 240-step RTX3060 ablation: canonical MATD3/MASAC and fixed obs wrappers.

Only V157 CTDE state representation changes. Actor/critic/replay share transform;
checkpoint records mode and Val100 evaluator automatically reenacts it.
Never imply short bounded smoke is 20k training, even when GPU safety PASSES.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v209_vanilla_lr_delay_probe import plan_command as v209_plan
from scripts.gpu.v208_20k_vanilla_plan import build
from scripts.gpu.v208_run_job import check_source,preflight,validate_bounded
from scripts.gpu.v206_actor_saturation_probe import evaluate
from scripts.gpu.v211_observation_preprocess import MODES


def plan_command(*,algorithm:str,mode:str,output_dir:Path,
                 actor_lr:float=0.0003,policy_delay:int=2,warmup_transitions:int|None=None,
                 steps:int=240):
    if algorithm not in ('matd3','masac'):raise ValueError('Unknown baseline')
    if mode not in MODES:raise ValueError('Unknown fixed transform')
    if steps not in (240,1000):raise ValueError('Bounded smoke 240 or one horizon 1000 only')
    if warmup_transitions is None:warmup_transitions=131072 if algorithm=='matd3' else 0
    if warmup_transitions not in (0,131072):raise ValueError('0 or exact 131072 uniform TD3 warmup')
    if algorithm=='masac' and (actor_lr!=0.0003 or policy_delay!=2):raise ValueError('MASAC canonical hparams only')
    if algorithm=='matd3':
        mapping={(3e-4,2):'v208_control',(1e-4,2):'actor_lr1e4_delay2',
                 (5e-5,2):'actor_lr5e5_delay2',(1e-4,4):'actor_lr1e4_delay4',
                 (3e-4,4):'actor_lr3e4_delay4'}
        name=mapping.get((actor_lr,policy_delay))
        if name is None:raise ValueError('Unrecognized pure TD3 hyperparam pair')
        cmd,meta=v209_plan(hardware='vast_12gb',variant='independent',name=name,output_dir=output_dir)
    else:
        p=build(hardware='vast_12gb',episodes=20000,seed=44,destination=output_dir)
        selected=next(k for k in p['runs'] if k['name']=='masac_independent')
        cmd=list(selected['worker_command_from_actual_parser'])
        edits={'--deferred-actor-every-vector-steps':'100',
               '--deferred-actor-dir':str(output_dir/'actors'),
               '--save-checkpoint':str(output_dir/'model.pt'),
               '--output':str(output_dir/'bounded_result.json')}
        for flag,value in edits.items():cmd[cmd.index(flag)+1]=value
        cmd+=['--steps','240']
        meta={'actor_lr':0.0003,'critic_lr':0.0003,'policy_delay':None,'seed':44,
              'envs':1024,'batch_size':2048,'updates_per_step':4,'replay':262144,'fp32':True,
              'variant':'independent'}
    cmd[cmd.index('--steps')+1]=str(steps)
    cmd.extend(['--v211-observation-transform',mode])
    if '--uniform-warmup-transitions' in cmd:
        cmd[cmd.index('--uniform-warmup-transitions')+1]=str(warmup_transitions)
    elif warmup_transitions:
        cmd.extend(['--uniform-warmup-transitions',str(warmup_transitions)])
    meta.update(algorithm=algorithm,observation_transform=mode,
                pure_vanilla_algorithm=True,warmup_transitions=warmup_transitions,
                vector_steps=steps)
    assert cmd[cmd.index('--replay-backend')+1]=='cuda_compact_fp32'
    assert cmd[cmd.index('--fp32-matmul-precision')+1]=='highest'
    assert cmd[cmd.index('--seed')+1]=='44'
    assert '--v210-proposed-pre-tanh-reg' not in cmd
    return cmd,meta


def run(*,algorithm:str,mode:str,output_dir:Path,actor_lr:float=0.0003,
        policy_delay:int=2,warmup_transitions:int|None=None,steps:int=240):
    if output_dir.exists():raise FileExistsError('Refusing to overwrite GPU evidence: '+str(output_dir))
    output_dir.mkdir(parents=True)
    check_source();preflight(hardware='vast_12gb',require_gpu=True)
    cmd,cfg=plan_command(algorithm=algorithm,mode=mode,output_dir=output_dir,
                         actor_lr=actor_lr,policy_delay=policy_delay,
                         warmup_transitions=warmup_transitions,steps=steps)
    (output_dir/'worker_cmd.json').write_text(json.dumps(cmd,indent=2)+'\n')
    env=os.environ.copy();env['WANDB_MODE']='disabled'
    env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src')+os.pathsep+env.get('PYTHONPATH','')
    start=time.monotonic()
    with (output_dir/'console.log').open('w') as log:
        proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
    return finalize_existing(output_dir=output_dir,algorithm=algorithm,mode=mode,steps=steps,
                             warmup_transitions=cfg['warmup_transitions'],config=cfg,
                             rc=proc.returncode,elapsed_sec=round(time.monotonic()-start,3))


def finalize_existing(*,output_dir:Path,algorithm:str,mode:str,steps:int,
                      warmup_transitions:int,config:dict,rc:int,elapsed_sec:float):
    """Validate immutable GPU outputs, including recovery from a harness assertion bug.

    The original run is NOT re-executed, only its files are checked and summarized.
    """
    if steps==240:
        bounded=validate_bounded(output_dir/'bounded_result.json',envs=1024,steps=steps,updates_per_vector_step=4)
        assert rc==1 and bounded['bounded_dataflow_pass']
    else:
        # V208 smoke helper only accepts zero completed episodes, but H1000
        # must finish 1024 whole episodes and still deliberately fail the 20k goal.
        raw_status=json.loads((output_dir/'bounded_result.json').read_text())
        assert rc==1
        assert raw_status['world_steps']==1000
        assert raw_status['overflow_checked_steps']==1000
        assert raw_status['true_transition_count']==1024000
        assert raw_status['training_episodes_completed']==1024
        assert raw_status['updates']>0
        assert raw_status['v183_replay_backend']=='cuda_compact_fp32'
        assert raw_status['error']=='Training episode goal unmet by max vector steps: 1024/20000'
        bounded={'bounded_dataflow_pass':True,'run_vector_steps':1000,
                 'optimizer_updates':raw_status['updates'],
                 'full_training_completed':False,'real_gpu_overflow_checked_steps':1000,
                 'expected_full_episodes_completed':1024,
                 'explanation':'Exact one-horizon bounded stop, NOT complete 20k training'}
    raw=json.loads((output_dir/'bounded_result.json').read_text())
    assert raw['v211_observation_transform']==mode
    assert raw['v211_transform_applied_to_actor_critic_replay']==(mode!='raw')
    assert raw['uniform_random_exploration_rows']==config['warmup_transitions']
    capture_step=200 if steps==240 else 1000
    actor_path=output_dir/f'actors/actor_step{capture_step:08d}.pt'
    probe=evaluate(checkpoint=actor_path,algorithm=algorithm)
    assert probe['v211_observation_transform']==mode
    (output_dir/'actor_probe.json').write_text(json.dumps(probe,indent=2)+'\n')
    updates=[json.loads(x) for x in (output_dir/'bounded_result.optimizer.jsonl').read_text().splitlines() if x]
    actors=[x for x in updates if x['metrics'].get('actor_grad_updated',0)>0]
    assert updates and actors
    result={'algorithm':algorithm,'observation_transform':mode,'training_seed':44,
       'config':config,'bounded':bounded,'duration_sec':elapsed_sec,
       'last_actor_grad_l2':actors[-1]['metrics']['actor_grad_norm_l2'],
       'last_critic_grad_l2':updates[-1]['metrics']['critic_grad_norm_l2'],
       'actor_updates':len(actors),'last_critic_loss':updates[-1]['metrics']['critic_loss'],
       'probe':probe,'training_full20k':False,'val100_complete':False}
    (output_dir/'verified_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('bounded','probe')},indent=2))
    print('PROBE',json.dumps({k:probe[k] for k in ('pretanh_abs_mean','action_abs_gt_099','tanh_derivative_mean')}))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--actor-lr',type=float,default=0.0003)
    p.add_argument('--policy-delay',type=int,default=2)
    p.add_argument('--uniform-warmup-transitions',type=int,default=None)
    p.add_argument('--steps',type=int,choices=(240,1000),default=240)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    opts=dict(algorithm=a.algorithm,mode=a.mode,output_dir=a.output_dir,
              actor_lr=a.actor_lr,policy_delay=a.policy_delay,
              warmup_transitions=a.uniform_warmup_transitions,steps=a.steps)
    if not a.execute:
        cmd,meta=plan_command(**opts)
        print(json.dumps({'DRY_RUN_ONLY':True,'command':cmd,'config':meta},indent=2))
    else:run(**opts)
if __name__=='__main__':main()
