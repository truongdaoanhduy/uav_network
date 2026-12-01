"""V210 PROPOSED (not vanilla) MATD3 policy-logit regularization / initialization GPU sweep.

Controlled V157 Warp smoke: 240 vector steps, E1024 B2048 U4 FP32,
seed44, critic LR3e-4, identical reference evaluation on Val100 seed144044.
DO NOT call V210 an original MATD3 baseline: modified actor loss / init.
"""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v209_vanilla_lr_delay_probe import plan_command as vanilla_command
from scripts.gpu.v208_run_job import check_source, preflight, validate_bounded
from scripts.gpu.v206_actor_saturation_probe import evaluate
CASES={
 'proposed_preg_1e3':{'lambda':1e-3,'final_init':False,'lr':3e-4},
 'proposed_preg_1e4':{'lambda':1e-4,'final_init':False,'lr':3e-4},
 'proposed_init_only':{'lambda':0.0,'final_init':True,'lr':3e-4},
 'proposed_preg_1e3_lr1e4':{'lambda':1e-3,'final_init':False,'lr':1e-4},
 'proposed_preg_1e3_plus_init':{'lambda':1e-3,'final_init':True,'lr':3e-4},
}

def plan_command(*,name:str,output_dir:Path):
 if name not in CASES:raise ValueError('Unrecognized proposed variant')
 c=CASES[name]
 cmd,meta=vanilla_command(name='v208_control' if c['lr']==3e-4 else 'actor_lr1e4_delay2',
                         hardware='vast_12gb',variant='independent',output_dir=output_dir)
 if c['lambda']:cmd+=['--v210-proposed-pre-tanh-reg',repr(c['lambda'])]
 if c['final_init']:cmd+=['--v210-proposed-actor-final-init']
 meta.update(proposed_pre_tanh_reg=c['lambda'],proposed_final_init=c['final_init'],
             modified_algorithm=bool(c['lambda']),noncanonical_initialization=c['final_init'])
 return cmd,meta

def run(name:str,output_dir:Path):
 if output_dir.exists():raise FileExistsError('Refuse to overwrite existing experiment '+str(output_dir))
 output_dir.mkdir(parents=True)
 check_source();preflight(hardware='vast_12gb',require_gpu=True)
 cmd,meta=plan_command(name=name,output_dir=output_dir)
 (output_dir/'worker_cmd.json').write_text(json.dumps(cmd,indent=2)+'\n')
 env=os.environ.copy();env['WANDB_MODE']='disabled'
 env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'research/zhang_xue/src')+os.pathsep+env.get('PYTHONPATH','')
 start=time.monotonic()
 with (output_dir/'console.log').open('w') as stream:
  result=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env)
 bounded=validate_bounded(output_dir/'bounded_result.json',envs=1024,steps=240,updates_per_vector_step=4)
 if result.returncode!=1 or not bounded['bounded_dataflow_pass']:
  raise RuntimeError(f'Unexpected CUDA smoke outcome: rc={result.returncode}, {bounded}; check console')
 report=json.loads((output_dir/'bounded_result.json').read_text())
 if meta['proposed_pre_tanh_reg']:
  assert report['v210_proposed_pre_tanh_reg_effective']==meta['proposed_pre_tanh_reg']
  assert report['v210_modified_algorithm_not_vanilla'] is True
 if meta['proposed_final_init']:
  assert report['v210_modified_initialization_not_frozen_v157'] is True
 if meta['actor_lr']<3e-4:
  assert report['v209_actor_lr_effective']==[meta['actor_lr']]
  assert report['v209_critic_lr_effective']==[3e-4]
 checkpoint=output_dir/'actors/actor_step00000200.pt'
 diagnostic=evaluate(checkpoint=checkpoint,algorithm='matd3')
 (output_dir/'step200_actor_probe.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
 rows=[json.loads(t) for t in (output_dir/'bounded_result.optimizer.jsonl').read_text().splitlines() if t]
 actor=[t for t in rows if t['metrics'].get('actor_grad_updated',0)>0]
 assert len(rows)==452 and len(actor)==226
 r={'name':name,'proposed_only_not_baseline':True,'config':meta,'bounded':bounded,
    'elapsed_sec':round(time.monotonic()-start,3),'step200_actor':diagnostic,
    'actor_grad_last':actor[-1]['metrics']['actor_grad_norm_l2'],
    'critic_grad_last':rows[-1]['metrics']['critic_grad_norm_l2'],
    'critic_loss_last':rows[-1]['metrics']['critic_loss'],
    'actual_preg_logged':any('v210_regularization_term' in t['metrics'] for t in actor),
    'full_20k_trained':False,'val100_completed':False}
 if meta['proposed_pre_tanh_reg']:assert r['actual_preg_logged']
 (output_dir/'verified_summary.json').write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps(r,indent=2))
 return r

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--name',choices=CASES,required=True)
 p.add_argument('--output-dir',required=True,type=Path)
 p.add_argument('--execute',action='store_true')
 a=p.parse_args()
 if not a.execute:
  cmd,meta=plan_command(name=a.name,output_dir=a.output_dir)
  print(json.dumps({'DRY_RUN_ONLY':True,'command':cmd,'meta':meta},indent=2));return
 run(a.name,a.output_dir)
if __name__=='__main__':main()
