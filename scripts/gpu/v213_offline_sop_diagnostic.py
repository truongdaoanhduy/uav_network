"""Read-only SOP-style action output normalization probe on saved MATD3 actors.

Reference: Wang et al., ICML 2020, SOP official code (AutumnWu).
This is NOT training, NOT a validated policy and NOT a baseline change.
For K=2, normalizing raw z by max(1, mean(|z|)) gives |z'|<=2
and hence mechanically forces |tanh(z')|<=0.9641<0.99.
That structural guarantee is NOT evidence of better mission return.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT,ROOT/'research/zhang_xue/src'):
    if str(p) not in sys.path:sys.path.insert(0,str(p))

def sop_normalize(raw):
    import torch
    return raw / raw.abs().mean(dim=-1,keepdim=True).clamp_min(1.)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    import torch,warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from scripts.gpu.v174_checkpoint_pool_eval import ActorOnlyCheckpoint
    from scripts.gpu.v211_observation_preprocess import transform
    wp.init()
    params=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',envs=64,device='cuda:0',seed=44)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(torch.device('cuda:0')))):
        world=WarpParallelMissionV80(params)
        world.guard()
    ob=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),wp.to_torch(world.buffers['mask']).float()).float()
    meta=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    obs=transform(ob,meta.get('v211_observation_transform','raw'))
    model=ActorOnlyCheckpoint.load(a.checkpoint,'matd3','cuda:0')
    with torch.no_grad():
        raw=torch.stack([model.actors[i](obs[:,i]) for i in range(6)],dim=1)
        z=sop_normalize(raw)
        aa=torch.tanh(raw)
        bb=torch.tanh(z)
        output={
            'checkpoint':str(a.checkpoint),'worlds':64,'coordinates':int(raw.numel()),'algorithm':'matd3',
            'reference':'Wang et al. ICML2020 SOP G=max(1, mean(abs(logits)))',
            'diagnostic_only':True,'trained_with_SOP':False,'heldout_val100':False,
            'before_abs_raw_mean':float(raw.abs().mean()),
            'before_saturated_fraction_abs_a_gt099':float((aa.abs()>.99).float().mean()),
            'after_abs_effective_logit_mean':float(z.abs().mean()),
            'after_abs_effective_logit_max':float(z.abs().max()),
            'after_saturated_fraction_abs_a_gt099':float((bb.abs()>.99).float().mean()),
            'after_tanh_derivative_mean':float((1-bb.square()).mean()),
            'mean_abs_action_change_from_frozen_policy':float((aa-bb).abs().mean()),
            'max_abs_action_change':float((aa-bb).abs().max()),
            'two_action_structural_bound':'|z_normalized|<=2, |action|<=tanh(2)<0.99',
        }
        assert z.abs().max()<=2.00001
        assert output['after_saturated_fraction_abs_a_gt099']==0
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
