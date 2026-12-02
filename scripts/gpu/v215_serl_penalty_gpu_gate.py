#!/usr/bin/env python3
"""V215 real GPU single-step penalty reward gate with true V157 world, no training."""
import json,os,sys
from pathlib import Path
import numpy as np,torch,warp as wp
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]
from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
from zhang_xue.gpu.v215_disk_math import disk_excess

def world():
    p=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
                                 envs=16,device='cuda:0',seed=44)
    return WarpParallelMissionV80(p)
def to(w,k): return wp.to_torch(w.buffers[k]).clone()

def run_step(action,weight=0):
    os.environ['UAV_V215_DISK_MODE']='0'
    os.environ['UAV_V215_DISK_PENALTY_WEIGHT']=str(weight)
    os.environ['UAV_V215_DISK_PENALTY_SQUARED']='0'
    w=world()
    cont=torch.tensor(action,device='cuda:0',dtype=torch.float32).reshape(1,1,2).expand(16,6,2).contiguous()
    disc=torch.zeros((16,6),device='cuda:0',dtype=torch.int32)
    w.step(wp.from_torch(cont),wp.from_torch(disc))
    result={k:to(w,k) for k in ('candidates','v_safe','positions','velocities','reward','reward_components')}
    if weight>0:result['disk_penalty']=to(w,'v215_disk_penalty')
    return result
def main():
    assert torch.cuda.is_available()
    a=[.8,.8];b=[1.,1.]
    base_a=run_step(a,0)
    pen_a=run_step(a,.1)
    base_b=run_step(b,0)
    pen_b=run_step(b,.1)
    expected_a=float(disk_excess(np.full((16,6,2),a),.1)[0])
    expected_b=float(disk_excess(np.full((16,6,2),b),.1)[0])
    report={'stage1_same_candidate':float((base_a['candidates']-base_b['candidates']).abs().max().item()),
            'stage2_same_safe':float((base_a['v_safe']-base_b['v_safe']).abs().max().item()),
            'legacy_no_penalty_same_reward':float((base_a['reward']-base_b['reward']).abs().max().item()),
            'expected_penalty_pair':[expected_a,expected_b],
            'actual_penalty_pair':[float(pen_a['disk_penalty'].mean().item()),float(pen_b['disk_penalty'].mean().item())],
            'new_reward_difference':float((pen_a['reward']-pen_b['reward']).mean().item()),
            'unchanged_candidate_with_penalty':float((base_a['candidates']-pen_a['candidates']).abs().max().item()),
            'unchanged_safe_with_penalty':float((base_a['v_safe']-pen_a['v_safe']).abs().max().item()),
            'reward_component5_delta':float((base_a['reward_components'][:,5]-pen_a['reward_components'][:,5]).mean().item()),
            'reward_component_sum_max_error':float((pen_a['reward_components'].sum(-1)-pen_a['reward']).abs().max().item()),
            'note':'MDP augmented reward, not a vanilla scenario; unchanged original actor/critic code'}
    assert report['stage1_same_candidate']==0
    assert report['stage2_same_safe']==0
    assert report['legacy_no_penalty_same_reward']==0
    assert abs(report['actual_penalty_pair'][0]-expected_a)<1e-6
    assert abs(report['actual_penalty_pair'][1]-expected_b)<1e-6
    assert abs(report['new_reward_difference']-(expected_b-expected_a))<5e-6
    assert report['unchanged_candidate_with_penalty']==0
    assert report['unchanged_safe_with_penalty']==0
    assert report['reward_component_sum_max_error']<1e-5
    p=Path('/workspace/v215_evidence/REAL_GPU_V215_SERL_REWARD_PENALTY_GATE.json')
    p.write_text(json.dumps(report,indent=2)+'\n')
    print('V215_REWARD_GPU_PASS',json.dumps(report))
if __name__=='__main__':main()
