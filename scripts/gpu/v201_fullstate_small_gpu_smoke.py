#!/usr/bin/env python3
"""Small real Warp→compact replay→learner→P02 fullstate save/load parity test.

This is NOT a session-12h Kaggle checkpoint/resume flow; no Actor bank continuation.
"""
from __future__ import annotations
import argparse,json,time,tempfile,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src'),str(ROOT/'scripts/gpu')]


def run():
    import torch,warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params,WarpParallelMissionV80
    from zhang_xue.learners.actor_adapter import encode_actor_input_torch
    from uav_network.algorithms.configuration.loader import load_learner_config
    from scripts.gpu.v199_independent_bmm import IndependentBMMMASAC
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    from scripts.gpu.p02_run_state import (save_full_state,read_full_state,apply_full_state,
                                           capture_rng,restore_rng)
    from scripts.gpu.episode_metrics_v87 import CompletedEpisodeTracker
    from uav_network.algorithms.core.action_types import Action
    assert torch.cuda.is_available()
    wp.init();torch.manual_seed(44);torch.set_float32_matmul_precision('highest')
    device='cuda:0';E=8;R=256;B=16
    cfg=load_learner_config(ROOT/'configs/learners/v145_core_e1024_b2048_cpu_r500k.yaml')
    cfg.masac.hidden_sizes=[16,16]
    params=GPUWorldV80Params.from_yaml(ROOT/'research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml',
                                     envs=E,device=device,seed=44)
    stream=wp.stream_from_torch(torch.cuda.current_stream(torch.device(device)))
    with wp.ScopedStream(stream):world=WarpParallelMissionV80(params);world.guard()
    learner=IndependentBMMMASAC(cfg,553,3318,device)
    replay=CudaCompactReplay(R,(6,553),3318,envs=E,final_capacity=32,device=device,seed=91)
    tracker=CompletedEpisodeTracker(E,e_max_j=float(params.e_max_j),num_targets=15)
    gt=torch.zeros(11,dtype=torch.int64,device=device)
    for i in range(3):
        obs=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                             wp.to_torch(world.buffers['mask']).float())
        act=learner.act_batch(obs,deterministic=False,return_tensors=True)
        a=act.continuous.contiguous();d=act.destination.int().contiguous()
        with wp.ScopedStream(stream):
            world.step(wp.from_torch(a,dtype=wp.float32),wp.from_torch(d,dtype=wp.int32))
        nx=encode_actor_input_torch(wp.to_torch(world.buffers['obs']),
                             wp.to_torch(world.buffers['mask']).float())
        reward=wp.to_torch(world.buffers['reward']).clone().float()
        terminated=wp.to_torch(world.buffers['terminated']).clone().float()
        replay.add_batch(obs,obs.reshape(E,-1),act,reward,nx,nx.reshape(E,-1),terminated)
        with wp.ScopedStream(stream):world.auto_reset_gpu()
    assert len(replay)==24
    batch=replay.sample(B)
    learner.update(batch)
    identity={'algorithm':'masac','scenario':'V157','device':device,'E':E,'R':R}
    with tempfile.TemporaryDirectory(prefix='v201_fullstate_') as folder:
        file=Path(folder)/'fullstate.pt'
        t=time.perf_counter()
        info=save_full_state(file,identity=identity,learner=learner,world=world,
                             replay=replay,tracker=tracker,gpu_totals=gt,
                             vector_step=3,result={'updates':1},
                             previous_totals=[0]*11,previous_step=0,
                             last_record=None,best_rank=None,best_checkpoint=None)
        bundle=read_full_state(file,identity)
        with wp.ScopedStream(stream):world2=WarpParallelMissionV80(params)
        replay2=CudaCompactReplay(R,(6,553),3318,envs=E,final_capacity=32,device=device,seed=123)
        tracker2=CompletedEpisodeTracker(E,e_max_j=float(params.e_max_j),num_targets=15)
        gt2=torch.zeros_like(gt)
        restored=apply_full_state(bundle,learner_cls=IndependentBMMMASAC,device=device,
                                   world=world2,replay=replay2,tracker=tracker2,gpu_totals=gt2)
        for x,y in zip(learner.parameters(),restored.parameters()):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        for k in replay.data:
            torch.testing.assert_close(replay.data[k][:replay.size],
                                       replay2.data[k][:replay2.size],rtol=0,atol=0)
        # Both optimizers + replay sampler RNG should continue same.
        sample1=replay.sample(B);sample2=replay2.sample(B)
        for key in sample1:torch.testing.assert_close(sample1[key],sample2[key],rtol=0,atol=0)
        torch.manual_seed(100)
        metric1=learner.update(sample1)
        torch.manual_seed(100)
        metric2=restored.update(sample2)
        for key in metric1:
            assert abs(metric1[key]-metric2[key])<5e-5,(key,metric1,metric2)
        for x,y in zip(learner.parameters(),restored.parameters()):
            torch.testing.assert_close(x,y,rtol=1e-4,atol=1e-5)
        out={'status':'PASS','gpu':torch.cuda.get_device_name(),'envs':E,'replay_capacity':R,
             'saved_vector_step':3,'initial_update_count':1,
             'post_restore_optimizer_updates':1,'checkpoint_bytes':info['size_bytes'],
             'fullstate_save_load_and_next_update_seconds':round(time.perf_counter()-t,3),
             'what_proven':'V157 Warp, compact FP16 replay, MASAC optimizer+alpha and RNG restored',
             'what_not_proven':'Kaggle 12h 1M, resume through deferred Actor bank & W&B/HF logs'}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    z=run();a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(z,indent=2)+'\n')
    print(json.dumps(z,indent=2))
