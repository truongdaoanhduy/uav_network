"""Post-hoc real-V157-Warp actor saturation monitor; no algorithm changes.

Takes an immutable actor-only checkpoint from V176. The 64 initial-world
observations are a fixed diagnostic, NOT a heldout Val100 evaluation. This
can detect the early catastrophic tanh saturation seen in V157/V204, but
cannot guarantee return or absence of later collapse.
"""
from __future__ import annotations
import argparse,json,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for path in (ROOT,ROOT/'research/zhang_xue/src'):
 if str(path) not in sys.path:sys.path.insert(0,str(path))

def evaluate(*,checkpoint:Path,algorithm:str,world_device='cuda:0',learner_device='cuda:0',worlds:int=64,seed:int=44):
 import warp as wp
 from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
 from zhang_xue.learners.actor_adapter import encode_actor_input_torch
 from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint
 if worlds<16 or worlds>512:raise ValueError('Diagnostic world count must be 16..512')
 if not torch.cuda.is_available():raise RuntimeError('Real CUDA GPU required for frozen V157 worlds')
 scenario=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
 wp.init()
 params=GPUWorldV80Params.from_yaml(scenario,envs=worlds,device=world_device,seed=seed)
 dev=torch.device(world_device)
 with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(dev))):
  world=WarpParallelMissionV80(params);world.guard()
 obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),wp.to_torch(world.buffers['mask']).float())
 if tuple(obs.shape)!=(worlds,6,553):raise RuntimeError('V157 observation drift')
 model=ActorOnlyCheckpoint.load(checkpoint,algorithm,learner_device)
 obs=obs.to(learner_device,dtype=torch.float32)
 from scripts.gpu.v211_observation_preprocess import transform,SUPPORTED_MODES as MODES
 meta=torch.load(checkpoint,map_location='cpu',weights_only=True)
 mode=meta.get('v211_observation_transform','raw')
 if mode not in MODES:raise ValueError('Unrecognized checkpoint observation transform')
 obs=transform(obs,mode)
 raw=[]
 with torch.no_grad():
  for i in range(6):
   v=model.actors[i](obs[:,i])
   if algorithm=='masac':v=v[...,:2]  # only mean logit used for deterministic evaluation
   raw.append(v)
  a=torch.stack(raw,dim=1)
  actions=torch.tanh(a)
  grad=1-actions.square()
  assert a.shape==(worlds,6,2)
  result={'checkpoint':str(checkpoint),'algorithm':algorithm,'worlds':worlds,'seed':seed,'v211_observation_transform':mode,
          'sampled_coordinates':int(actions.numel()),'source':'frozen V157 first observation per world; NOT Val100',
          'fp32_input':obs.dtype==torch.float32,'fp32_raw':a.dtype==torch.float32,
          'pretanh_abs_mean':float(a.abs().mean()),'pretanh_abs_max':float(a.abs().max()),
          'action_abs_gt_099':float((actions.abs()>.99).float().mean()),
          'action_abs_gt_0999':float((actions.abs()>.999).float().mean()),
          'tanh_derivative_mean':float(grad.mean()),
          'per_uav_saturation':[float((actions[:,i].abs()>.99).float().mean()) for i in range(6)]}
  result['possible_tanh_collapse']=result['action_abs_gt_099']>=.95 and result['tanh_derivative_mean']<1e-3
  return result

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--checkpoint',required=True,type=Path)
 p.add_argument('--algorithm',choices=('matd3','masac'),required=True)
 p.add_argument('--world-device',default='cuda:0')
 p.add_argument('--learner-device',default='cuda:0')
 p.add_argument('--worlds',type=int,default=64)
 p.add_argument('--seed',type=int,default=44)
 p.add_argument('--output',type=Path,default=None)
 args=p.parse_args()
 data=evaluate(checkpoint=args.checkpoint,algorithm=args.algorithm,world_device=args.world_device,
               learner_device=args.learner_device,worlds=args.worlds,seed=args.seed)
 if args.output:
  args.output.parent.mkdir(parents=True,exist_ok=True)
  args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(data,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
