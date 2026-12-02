#!/usr/bin/env python3
"""V217 real CUDA matched-world causal action-layer diagnostic, no physics edits.

Original V157 world and original mode=0 disk projection. Compare cloned worlds
with the SAME seed, SAME preconditioning action sequence and SAME comm actions.
Only the final 2-D continuous action changes. Report exact stage-level aliasing:
raw -> decoded -> candidate (acceleration) -> v_safe (shield) -> 1-step reward.

Finite action pairs here are controlled physics experiments, NOT rollouts of a
learned actor and NOT a proof that every future return is identical.
"""
from __future__ import annotations
import hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
import torch,warp as wp

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.gpu.v215_disk_math import square_to_disk
from zhang_xue.gpu.mission_v80 import WarpParallelMissionV80,GPUWorldV80Params
PAIR_CHOICES={
 "unit_disk_outer_radial_alias":((.8,.8),(1.,1.)),
 "acceleration_inside_disk_same_ray":((.25,.25),(.5,.5)),
 "acceleration_large_inside_disk_same_ray":((.35,.35),(.55,.55)),
 "small_action_positive_control":((.05,.05),(.12,.12)),
 "different_heading_positive_control":((.7,0.),(0.,.7)),
 "outer_disc_radial_negative":((-.8,-.8),(-1.,-1.)),
 "shield_candidate_search_a":((.9,.1),(.1,.9)),
 "shield_candidate_search_b":((.9,-.1),(.1,-.9)),
 "shield_candidate_search_c":((-.9,.1),(-.1,.9)),
}

def _world(seed,worlds):
    cfg=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
                                   envs=worlds,device='cuda:0',seed=seed)
    obj=WarpParallelMissionV80(cfg)
    obj.guard()
    return obj
def _get(w,name):return wp.to_torch(w.buffers[name]).detach().clone().float()
def _advance(world,act,dis):
    world.step(wp.from_torch(act,dtype=wp.float32),wp.from_torch(dis,dtype=wp.int32))
def clamp_reference_numpy(previous:np.ndarray,raw:np.ndarray,v_max=15.,a_max=5.,dt=1.):
    """Literal math mirror of Warp _clamp_vel_v80, for TEST ORACLE only."""
    decoded=np.asarray(square_to_disk(np.asarray(raw,dtype=np.float32),0),dtype=np.float64)
    command=decoded*v_max
    dv=command-previous
    r=np.linalg.norm(dv,axis=-1,keepdims=True)
    dv=dv*np.minimum(1.,a_max*dt/np.maximum(r,1.e-12))
    new=previous+dv
    newr=np.linalg.norm(new,axis=-1,keepdims=True)
    return new*np.minimum(1.,v_max/np.maximum(newr,1.e-12))

def _metrics(a,b,eps=1.e-5):
    d=torch.linalg.vector_norm(a-b,dim=-1)
    return dict(max_delta=float(d.max()),mean_delta=float(d.mean()),
                equal_fraction_tol1e5=float((d<eps).float().mean()))

def compare_pair(*,name,a,b,ctx,seed,worlds,prestep=0):
    w1,w2=_world(seed,worlds),_world(seed,worlds)
    dev=torch.device('cuda:0')
    assert torch.equal(_get(w1,'positions'),_get(w2,'positions'))
    assert torch.equal(_get(w1,'velocities'),_get(w2,'velocities'))
    disc=torch.zeros((worlds,6),device=dev,dtype=torch.int32)
    gen=torch.Generator(device=dev).manual_seed(777+seed)
    for t in range(prestep):
        # Same action in both worlds ensures matching latent state + RNG timeline.
        raw=(torch.rand((worlds,6,2),generator=gen,device=dev,dtype=torch.float32)*2.-1.).contiguous()
        _advance(w1,raw,disc);_advance(w2,raw,disc)
    assert torch.equal(_get(w1,'positions'),_get(w2,'positions'))
    assert torch.equal(_get(w1,'velocities'),_get(w2,'velocities'))
    prev=_get(w1,'velocities')
    a=torch.tensor(a,device=dev).reshape(1,1,2).expand(worlds,6,2).contiguous()
    b=torch.tensor(b,device=dev).reshape(1,1,2).expand(worlds,6,2).contiguous()
    # Direct stage-0 and stage-1 reference, used only to distinguish causes.
    deca=torch.as_tensor(square_to_disk(a.cpu().numpy(),0),device=dev)
    decb=torch.as_tensor(square_to_disk(b.cpu().numpy(),0),device=dev)
    commanded_a=deca*15.
    commanded_b=decb*15.
    expected_cand_a=clamp_reference_numpy(prev.cpu().numpy(),a.cpu().numpy())
    expected_cand_b=clamp_reference_numpy(prev.cpu().numpy(),b.cpu().numpy())
    _advance(w1,a,disc);_advance(w2,b,disc)
    cand1=_get(w1,'candidates');cand2=_get(w2,'candidates')
    va=_get(w1,'v_safe');vb=_get(w2,'v_safe')
    assert np.max(np.abs(expected_cand_a-cand1.cpu().numpy()))<2.e-5
    assert np.max(np.abs(expected_cand_b-cand2.cpu().numpy()))<2.e-5
    cm=_metrics(cand1,cand2);sm=_metrics(va,vb)
    cand_delta=torch.linalg.vector_norm(cand1-cand2,dim=-1)
    safe_delta=torch.linalg.vector_norm(va-vb,dim=-1)
    only_shield=((cand_delta>1.e-3)&(safe_delta<1.e-5))
    both_shield=(torch.linalg.vector_norm(cand1-va,dim=-1)>1.e-3).float().mean()
    out=dict(pair=name,context=ctx,presteps=prestep,worlds=worlds,
             action_a=a[0,0].tolist(),action_b=b[0,0].tolist(),
             decoded_velocity_delta_mps=float(torch.linalg.vector_norm(commanded_a-commanded_b,dim=-1).mean()),
             decoder_equal_fraction=_metrics(deca,decb)['equal_fraction_tol1e5'],
             candidate_stage=cm,shielded_stage=sm,
             accel_only_alias_fraction=float(((torch.linalg.vector_norm(commanded_a-commanded_b,dim=-1)>1.e-3)&(cand_delta<1.e-5)).float().mean()),
             shield_only_alias_fraction=float(only_shield.float().mean()),
             shield_intervention_fraction_context_A=float(both_shield),
             position_delta=_metrics(_get(w1,'positions')[:,:6],_get(w2,'positions')[:,:6]),
             reward_mean_a=float(_get(w1,'reward').mean()),
             reward_mean_b=float(_get(w2,'reward').mean()),
             reward_max_abs_diff=float((_get(w1,'reward')-_get(w2,'reward')).abs().max()),
             exact_state_match_prior=True)
    return out
def main():
    os.environ['UAV_V215_DISK_MODE']='0'
    os.environ['UAV_V215_DISK_PENALTY_WEIGHT']='0'
    torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available()
    wp.init()
    raw=str(ROOT/'uav_network/algorithms/baselines/canonical_continuous.py')
    scenario=ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml'
    assert hashlib.sha256(Path(raw).read_bytes()).hexdigest()=='b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135'
    assert hashlib.sha256(scenario.read_bytes()).hexdigest()=='8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530'
    out={}
    for ctx,steps in [('initial_zero_or_low_velocity',0),('identical_history_10',10),('identical_history_45',45)]:
        out[ctx]={}
        for name,pair in PAIR_CHOICES.items():
            x=compare_pair(name=name,a=pair[0],b=pair[1],ctx=ctx,prestep=steps,worlds=16,seed=44)
            out[ctx][name]=x
            print('GPU_PAIR',ctx,name,'nominal',round(x['decoded_velocity_delta_mps'],6),
                 'cand_equal',round(x['candidate_stage']['equal_fraction_tol1e5'],5),
                 'safe_equal',round(x['shielded_stage']['equal_fraction_tol1e5'],5),
                 'shield_unique',round(x['shield_only_alias_fraction'],5),flush=True)
    # Exact physics structural assertions on worlds at t=0
    d=out['initial_zero_or_low_velocity']
    assert d['unit_disk_outer_radial_alias']['decoded_velocity_delta_mps'] <1.e-5
    assert d['unit_disk_outer_radial_alias']['candidate_stage']['max_delta']<1.e-5
    assert d['acceleration_inside_disk_same_ray']['decoded_velocity_delta_mps']>3.
    assert d['acceleration_inside_disk_same_ray']['candidate_stage']['max_delta']<1.e-4
    assert d['small_action_positive_control']['candidate_stage']['max_delta']>0.1
    assert d['different_heading_positive_control']['candidate_stage']['max_delta']>0.1
    p=Path('/workspace/v217_evidence/REAL_GPU_PHYSICS_3_STAGE_PAIRED_16W.json')
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(dict(
         gpu=torch.cuda.get_device_name(0),seed=44,real_cuda=True,
         source_sha=hashlib.sha256(Path(raw).read_bytes()).hexdigest(),
         scenario_sha=hashlib.sha256(scenario.read_bytes()).hexdigest(),
         worlds=16,pair_types=9,contexts=3,
         modes='Original V80 disk decoder + actual accel cap + actual V80 shield only',
         results=out,
         interpretation='Same-action output in physical layer does not alone establish critic learning as causal source. Shield-only alias measured separately; no disabling safety, no reward modifications.'),indent=2)+'\n')
    print('V217_REAL_GPU_3_STAGE_PASS',p,flush=True)
if __name__=='__main__':main()
