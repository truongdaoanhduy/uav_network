"""Pure operational (non-algorithmic) V157 RL budget and FP32 memory calculator.

All time/episode estimates assume exactly H steps/episode. Actual termination,
GPU utilization, UTD and post-training Eval differ; DO NOT interpret as timing.
"""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts.gpu.v196_cuda_compact_replay import compact_bytes

CONFIGS=[
 {'system':'Kaggle_T4x2_FP32','cards':2,'per_card_gib':16,'envs':512,'batch':2048,'updates':2,'replay':524288,'dtype':'fp32','stride_11k':2000,'stride_20k':4000,'world_device':'cuda:0','learner_device':'cuda:1','reserve_gib':4.0},
 {'system':'Kaggle_T4x2_FP16_storage_ablation','cards':2,'per_card_gib':16,'envs':1024,'batch':2048,'updates':4,'replay':1024000,'dtype':'fp16','stride_11k':1000,'stride_20k':2000,'world_device':'cuda:0','learner_device':'cuda:1','reserve_gib':4.0},
 {'system':'Vast_RTX3060_12GiB_FP32','cards':1,'per_card_gib':12,'envs':256,'batch':2048,'updates':1,'replay':262144,'dtype':'fp32','stride_11k':4000,'stride_20k':8000,'world_device':'cuda:0','learner_device':'cuda:0','reserve_gib':5.5},
 {'system':'Vast_RTX3090_4090_24GiB_FP32','cards':1,'per_card_gib':24,'envs':1024,'batch':2048,'updates':4,'replay':1024000,'dtype':'fp32','stride_11k':1000,'stride_20k':2000,'world_device':'cuda:0','learner_device':'cuda:0','reserve_gib':5.5},
]

def rows(episodes:int,horizon:int=1000):
 if episodes not in (11000,20000) or horizon!=1000:
  raise ValueError('Only frozen V157 H1000, 11000/20000 episodes supported')
 answer=[]
 for c in CONFIGS:
  e,b,u,r=(c[k] for k in ('envs','batch','updates','replay'))
  replay=compact_bytes(r,e,obs_storage_dtype=c['dtype'])/2**30
  steps=math.ceil(episodes*horizon/e)
  stride=c['stride_11k' if episodes==11000 else 'stride_20k']
  # Step0, every stride, and final if not already snapped at an interval.
  snaps=1+math.ceil(steps/stride)
  answer.append({**{k:v for k,v in c.items() if not k.startswith('stride_')},
                 'train_target_episodes':episodes,'horizon':horizon,
                 'sample_exposure_per_transition':b*u/e,
                 'optimizer_updates_per_transition':u/e,
                 'capacity_vector_steps':r//e,
                 'horizon_equivalent':r/e/horizon,
                 'estimated_vec_steps_if_all_horizon':steps,
                 'estimated_updates_after_warmup_upper_bound':steps*u,
                 'snapshot_stride_vector_steps':stride,
                 'estimated_actor_candidates_if_all_horizon':snaps,
                 'estimated_validation_episodes':snaps*100,
                 'test_episodes':1000,
                 'replay_allocated_gib':round(replay,4),
                 'replay_plus_safety_reserve_gib':round(replay+c['reserve_gib'],4),
                 'fits_reserved_budget_by_nominal_card':replay+c['reserve_gib']<=c['per_card_gib'],
                 'warning':'Card capacities never pool across GPUs. CUDA runtime/other apps reduce free memory. Check live preflight.'})
 return answer

def main():
 p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,choices=(11000,20000),default=11000)
 p.add_argument('--json',type=Path);p.add_argument('--csv',type=Path);a=p.parse_args()
 data=rows(a.episodes)
 if a.json:a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
 if a.csv:a.csv.parent.mkdir(parents=True,exist_ok=True);f=a.csv.open('w',newline='');w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data);f.close()
 print(json.dumps(data,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
