#!/usr/bin/env python3
"""No-training paired V293 vs V294 pre-tanh logits on identical reset data."""
import json,sys,torch,warp as wp
from pathlib import Path
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params
from zhang_xue.gpu.mission_v288 import WarpParallelMissionV288
from zhang_xue.learners.actor_adapter import encode_actor_observation_v277
from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
from zhang_xue.gpu.zhang_eq26_footprint_v287 import eq26_footprint_from_world_v287
from uav_network.algorithms.configuration.loader import load_learner_config
from uav_network.algorithms.baselines.zhang55_learned_comm_matd3 import (
  ZhangV293SmallerSceneMATD3,ZhangV294DDPGSmallHeadMATD3)

ROOT=Path(__file__).resolve().parents[2]

def main():
    device=sys.argv[1] if len(sys.argv)>1 else 'cpu'
    envs=int(sys.argv[2]) if len(sys.argv)>2 else 128
    p=GPUWorldV80Params.from_yaml(
       ROOT/'research/zhang_xue/configs/scenario_v293_t15_b10_no_network3.yaml',
       envs=envs,device=device,seed=44,zhang_force_action=True,
       zhang_reward_no_shield=True,emit_pooled_observation=False,
       scenario_overrides=['w_loc_team=0','exploration_reward_mode=ds_ignorance',
           'enable_peer_dissemination=true','enable_data_mule_forwarding=true'])
    w=WarpParallelMissionV288(p)
    obs=encode_actor_observation_v277(
         wp.to_torch(w.buffers['obs']),wp.to_torch(w.buffers['mask']).float(),
         'zhang_eq26_footprint95',
         local_ds=local_ds_from_world_v280(w,learner_device=device),
         building_fov=eq26_footprint_from_world_v287(w,learner_device=device))
    assert obs.shape==(envs,6,95)
    cfg=load_learner_config(ROOT/'configs/learners/v85_canonical_matd3_masac_baseline.yaml')
    cases={}
    for name,cls in [('V293_default',ZhangV293SmallerSceneMATD3),
                     ('V294_small_head',ZhangV294DDPGSmallHeadMATD3)]:
        torch.manual_seed(44)
        v=cls(cfg,95,570,device=device)
        v.actors.eval()
        with torch.no_grad():
            z=torch.stack([v.actors[i](obs[:,i])[:,:2] for i in range(6)],dim=1)
            a=torch.tanh(z)
        cases[name]={
            'pre_tanh_abs_mean':float(z.abs().mean()),
            'pre_tanh_abs_max':float(z.abs().max()),
            'pre_tanh_abs_p95':float(torch.quantile(z.abs().flatten(),.95)),
            'saturation_gt_099_pct':float((a.abs()>.99).float().mean()*100),
            'motion_action_abs_mean':float(a.abs().mean()),
            'motion_action_xy_means':[float(v) for v in a.mean(dim=(0,1)).tolist()],
        }
    print(json.dumps({'source':'V293 real reset observation encoded as Actor 95D',
                      'seed':44,'envs':envs,'device':device,'checkpoint_loaded':False,
                      'gradient_updates':0,'cases':cases},indent=2))

if __name__=='__main__': main()
