"""V209 MATD3 actor-only LR / textbook policy_delay sweep, preserving canonical loss and critic LR.

Exact V208 B2048 U4 FP32 smoke on real CUDA; each run gets a new seed44 Warp
world and new optimizer and replay, 240 vector steps.  Not a convergence proof.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v208_20k_vanilla_plan import build
from scripts.gpu.v208_run_job import check_source, preflight, validate_bounded
from scripts.gpu.v206_actor_saturation_probe import evaluate

CASES={'v208_control':(None,None),
       'actor_lr1e4_delay2':(1e-4,2),
       'actor_lr5e5_delay2':(5e-5,2),
       'actor_lr1e4_delay4':(1e-4,4),
       'actor_lr3e4_delay4':(3e-4,4)}

def plan_command(*,hardware:str='vast_12gb',variant:str='independent',name:str='actor_lr1e4_delay2',output_dir:Path):
    if name not in CASES:raise ValueError('Unrecognized experiment case')
    if variant not in ('shared','independent'):raise ValueError('Invalid sharing')
    lr,delay=CASES[name]
    config=build(hardware=hardware,episodes=20000,seed=44,destination=output_dir)
    selected=next(x for x in config['runs'] if x['name']=='matd3_'+variant)
    command=list(selected['worker_command_from_actual_parser'])
    edit={'--deferred-actor-every-vector-steps':'100',
          '--deferred-actor-dir':str(output_dir/'actors'),
          '--save-checkpoint':str(output_dir/'model.pt'),
          '--output':str(output_dir/'bounded_result.json')}
    for key,value in edit.items():
        command[command.index(key)+1]=value
    command+=['--steps','240']
    if lr is not None:command+=['--v209-matd3-actor-lr',repr(lr)]
    if delay is not None:command+=['--v209-matd3-policy-delay',str(delay)]
    assert '--replay-backend' in command and command[command.index('--replay-backend')+1]=='cuda_compact_fp32'
    assert '--fp32-matmul-precision' in command and command[command.index('--fp32-matmul-precision')+1]=='highest'
    return command,{'actor_lr':(3e-4 if lr is None else lr),'critic_lr':3e-4,
                    'policy_delay':(2 if delay is None else delay),
                    'eps':20000,'envs':1024,'batch_size':2048,'updates_per_step':4,
                    'replay':config['replay_capacity'],'fp32':True,'seed':44,'variant':variant}

def run(*,name:str,hardware:str,variant:str,output_dir:Path):
    if output_dir.exists():raise FileExistsError('Refuse to overwrite recorded experiment: '+str(output_dir))
    output_dir.mkdir(parents=True)
    check_source()
    hw=preflight(hardware=hardware,require_gpu=True)
    command,config=plan_command(hardware=hardware,variant=variant,name=name,output_dir=output_dir)
    (output_dir/'worker_cmd.json').write_text(json.dumps(command,indent=2)+'\n')
    env=os.environ.copy();env['WANDB_MODE']='disabled'
    env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src')+os.pathsep+env.get('PYTHONPATH','')
    start=time.monotonic()
    with (output_dir/'console.log').open('w') as f:
        proc=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
    data=validate_bounded(output_dir/'bounded_result.json',envs=1024,steps=240,updates_per_vector_step=4)
    if proc.returncode!=1 or not data['bounded_dataflow_pass']:
        raise RuntimeError(f'Unexpected GPU smoke outcome rc={proc.returncode} {data}, console={output_dir}/console.log')
    raw=json.loads((output_dir/'bounded_result.json').read_text())
    actual=raw.get('v209_actor_lr_effective',None)
    observed=raw.get('v209_critic_lr_effective',None)
    if name!='v208_control':
        assert actual==[config['actor_lr']],(actual,config)
        assert observed==[3e-4],observed
        assert raw['v209_policy_delay_effective']==config['policy_delay']
    step200=output_dir/'actors/actor_step00000200.pt'
    diagnostic=evaluate(checkpoint=step200,algorithm='matd3',world_device=hw['required_world_device'],learner_device=hw['required_learner_device'])
    (output_dir/'step200_actor_probe.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    steps=[json.loads(line) for line in (output_dir/'bounded_result.optimizer.jsonl').read_text().splitlines() if line]
    actor_steps=[x for x in steps if x['metrics'].get('actor_grad_updated',0.0)>0]
    record={'experiment':name,'branch':'V209 V208 vanilla algo unchanged','config':config,
            'elapsed_sec':round(time.monotonic()-start,3),'bounded':data,
            'last_actor_grad':actor_steps[-1]['metrics']['actor_grad_norm_l2'],
            'last_actor_update_optimizer_step':actor_steps[-1]['optimizer_step'],
            'last_critic_grad':steps[-1]['metrics']['critic_grad_norm_l2'],
            'last_critic_loss':steps[-1]['metrics']['critic_loss'],
            'actor_updates_done':len(actor_steps),
            'actor_diagnostic_step200':diagnostic,'full_train20k':False,'val100_done':False}
    (output_dir/'verified_summary.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))
    return record

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--name',choices=CASES,required=True)
 p.add_argument('--hardware',choices=('vast_12gb','vast_24gb','kaggle_2xt4'),default='vast_12gb')
 p.add_argument('--variant',choices=('independent','shared'),default='independent')
 p.add_argument('--output-dir',type=Path,required=True)
 p.add_argument('--execute',action='store_true')
 args=p.parse_args()
 if not args.execute:
  cmd,config=plan_command(hardware=args.hardware,variant=args.variant,name=args.name,output_dir=args.output_dir)
  print(json.dumps({'DRY_RUN_ONLY':True,'worker_command':cmd,'config':config},indent=2));return
 run(name=args.name,hardware=args.hardware,variant=args.variant,output_dir=args.output_dir)
if __name__=='__main__':main()
