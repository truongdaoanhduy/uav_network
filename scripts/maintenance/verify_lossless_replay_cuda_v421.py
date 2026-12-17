"""Measure full boundary replay with real E1024 Warp steps and 32 learner updates."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'research/zhang_xue/src')]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--algo',choices=('matd3','masac'),required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args(argv)
    if args.output.exists():raise FileExistsError('Choose a new measurement output file')
    import torch
    import warp as wp
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,_baseline_source_digest
    from baselines_clean.runtime_guards_v421 import make_env_v421
    from baselines_clean.unified_e2e_agents_v414 import build_agent,build_replay_buffer
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    from audit.track3.t4_fp32_memory_preflight_v395 import estimate_track3_fp32,require_free_vram
    configure_strict_fp32()
    device=torch.device(args.device)
    if device.type!='cuda' or device.index is None or not torch.cuda.is_available():
        raise RuntimeError('This measurement requires an explicit available CUDA device')
    torch.cuda.set_device(device)
    torch.manual_seed(44)
    report=dict(status='RUNNING',algo=args.algo,envs=1024,replay_capacity=1000448,
        boundary_capacity=1000448,batch_size=2048,utd=4,world_steps=8,fp32=True,
        readiness_measurement_only=True,source_sha256=_baseline_source_digest(),
        torch_version=torch.__version__,warp_version=wp.__version__,
        device_name=torch.cuda.get_device_name(device),stages=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    def save():
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    def stage(name):
        torch.cuda.synchronize(device)
        row=dict(stage=name,free_total_bytes=list(torch.cuda.mem_get_info(device)),
            torch_allocated_bytes=torch.cuda.memory_allocated(device),
            torch_reserved_bytes=torch.cuda.memory_reserved(device),
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        report['stages'].append(row);save();print(json.dumps(row),flush=True)
    try:
        budget=estimate_track3_fp32(envs=1024,T=977,batch=2048,obs_dim=91,cont_dim=5,
                                   boundary_cap=1000448,q_cap=200)
        report['preflight']=require_free_vram(budget,args.device)
        stage('before')
        env=make_env_v421(use_warp=True,num_envs=1024,obs_dim=91,cont_dim=5,disc_dim=8,
            horizon=1000,device=device,seed=44,reward_mode='auto',strict_host_checks=False)
        env.world._launch=NarrowInjectLaunchV421(env.world._launch)
        obs=env.reset(seed=44);stage('world1024')
        replay=build_replay_buffer(num_envs=1024,steps_per_env=977,num_agents=6,
            obs_dim=91,cont_dim=5,disc_dim=8,device=device)
        assert replay.boundary_capacity==1000448
        replay.boundary_next_obs.zero_();replay.obs.zero_()
        stage('full_replay_touched')
        agent=build_agent(algo=args.algo,share_param=True,num_agents=6,obs_dim=91,cont_dim=5,
            disc_dim=8,device=device,seed=44,num_envs=1024,xy_geometry='radial_disk',
            tau=.01,pre_tanh_reg=.001 if args.algo=='matd3' else 0.)
        for _ in range(8):
            cont,disc=agent.act(obs,explore=True)
            nxt,reward,term,trunc,done,info=env.step(cont,disc,auto_reset=True)
            assert torch.isfinite(nxt).all() and torch.isfinite(reward).all()
            assert not info['overflow'].any()
            replay.add_step(obs=obs,act_cont=cont,reward=reward,next_obs=nxt,
                            terminated=term,truncated=trunc,act_disc=disc)
            obs=info['reset_obs']
            for _ in range(4):
                batch=replay.sample(2048);assert batch['valid_mask'].all()
                diagnostics=agent.update(batch)
                for key,value in diagnostics.items():
                    if isinstance(value,torch.Tensor):assert torch.isfinite(value).all(),key
        stage('8_world_steps_32_updates')
        report.update(status='PASS',replay_tensor_bytes=replay.estimate_vram_bytes()['total_bytes'])
    except Exception as exc:
        report.update(status='FAIL',error=repr(exc));raise
    finally:
        report['elapsed_s']=time.monotonic()-start;save()
    return 0

if __name__=='__main__':raise SystemExit(main())
