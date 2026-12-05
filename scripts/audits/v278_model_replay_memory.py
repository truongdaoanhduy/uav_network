"""Exact local model parameter counts and FP32 replay allocation size. No training."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
import torch
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3,CanonicalContinuousMASAC
from scripts.gpu.v196_cuda_compact_replay import compact_bytes
cfg=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
result=[]
for cls in (CanonicalContinuousMATD3,CanonicalContinuousMASAC):
 for d in (553,353):
  torch.manual_seed(44)
  l=cls(cfg,observation_dim=d,state_dim=d*6,device='cpu')
  modules={k:v for k,v in vars(l).items() if isinstance(v,torch.nn.Module)}
  param_by_module={k:sum(p.numel() for p in v.parameters()) for k,v in modules.items()}
  num=sum(param_by_module.values())
  r=compact_bytes(524288,1024,d,final_capacity=65536,obs_storage_dtype='fp32')
  result.append({'algorithm':l.algorithm,'actor_dim':d,'critic_joint_obs_dim':d*6,'critic_joint_obs_action_dim':d*6+12,'param_count_all':num,'param_count_by_module':param_by_module,'model_weights_fp32_MiB':num*4/2**20,'replay_compact_FP32_R524288_GiB':r/2**30})
p=ROOT/'artifacts/v278_obs_experiments/V278_MODEL_REPLAY_MEMORY.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
