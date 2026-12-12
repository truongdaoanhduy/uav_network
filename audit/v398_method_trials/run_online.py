"""One named remedy on real Neighbor82 World, with production train/eval loop."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import fcntl
import inspect
import json
from pathlib import Path
import sys
import time
import torch
from audit.v398_method_trials import methods
from audit.v398_method_trials.run_one import digest,telemetry
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--case',choices=methods.CASES,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--world-device',default='cpu',choices=['cpu','cuda:0'])
    p.add_argument('--seed',type=int,default=44)
    p.add_argument('--outer-steps',type=int,default=1032)
    p.add_argument('--every',type=int,default=200)
    p.add_argument('--experimental-cpu-no-avx',action='store_true')
    p.add_argument('--warp-cache-dir',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.outer_steps<=32 or a.every<1:
        p.error('outer-steps must exceed 32 and every must be positive')
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    host_lock=Path(__file__).with_name('.single_trial.lock').open('a')
    fcntl.flock(host_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    output_lock=a.out.with_suffix(a.out.suffix+'.lock')
    with output_lock.open('x') as f:
        f.write(json.dumps(vars(a),default=str))
    runner.configure_strict_fp32();torch.set_num_threads(2);torch.manual_seed(a.seed)
    device=runner.resolve_device(a.device);world_device=runner.resolve_device(a.world_device)
    spec=methods.CASES[a.case]
    sources=[__file__,inspect.getfile(methods),inspect.getfile(runner),
             inspect.getfile(methods.CanonicalMATD3FP32),inspect.getfile(methods.FastMATD3SimbaV2FP32)]
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v396_matd3_followup'))
    if a.experimental_cpu_no_avx:
        if world_device.type!='cpu' or a.warp_cache_dir is None:
            p.error('experimental no-AVX path needs CPU World and explicit cache')
        from experimental_cpu_target_guard import install_cpu_target_guard
        install_cpu_target_guard();sources.append(inspect.getfile(install_cpu_target_guard))
    if a.warp_cache_dir:
        import warp as wp
        wp.config.kernel_cache_dir=str(a.warp_cache_dir)
    agents=[];rows=[];world_configs=[];last_batch=None;last_result=None
    original_build=runner.build_agent;original_env=runner._make_env

    def make_agent(algo,share_param,num_agents,obs_dim,cont_dim,disc_dim,device,seed,**kwargs):
        if not share_param or cont_dim!=4:
            raise ValueError('Trial supports shared Neighbor82 four-channel control only')
        with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
            torch.manual_seed(seed)
            agent=methods.build_trial(spec,num_agents=num_agents,obs_dim=obs_dim,disc_dim=disc_dim,
                                      device=device,num_envs=kwargs.get('num_envs',8))
        if spec.family=='canonical' and (spec.obs_norm or spec.center_only or spec.reward_norm):
            def update_normalizers(obs,reward,done,*,alive_mask=None):
                if spec.obs_norm or spec.center_only:
                    alive=agent.adapter.get_alive_mask(obs,alive_mask)
                    agent.obs_norm.update(obs,mask=alive)
                if spec.reward_norm:
                    agent.rew_norm.update(reward,done)
            agent.update_normalizers=update_normalizers
        original_update=agent.update
        def measured_update(batch):
            nonlocal last_batch,last_result
            if not rows:
                row=telemetry(agent,batch)
                row['population']='current sampled training minibatch, not all replay/world states'
                rows.append(row);print('V398_ONLINE_TRACE',json.dumps(row),flush=True)
            result=original_update(batch)
            last_batch,last_result=batch,result
            if agent.update_steps==1 or agent.update_steps%a.every==0:
                row=telemetry(agent,batch,result)
                row['population']='current sampled training minibatch, not all replay/world states'
                rows.append(row);print('V398_ONLINE_TRACE',json.dumps(row),flush=True)
            return result
        agent.update=measured_update
        agents.append(agent)
        return agent

    def make_env(*args,**kwargs):
        if world_device!=device:
            if args or world_device.type!='cpu' or device.type!='cuda':
                raise ValueError('Only CPU World + CUDA learner bridge supported')
            from mixed_world_adapter import BridgedWarpCPUEnv
            if inspect.getfile(BridgedWarpCPUEnv) not in sources:
                sources.append(inspect.getfile(BridgedWarpCPUEnv))
            env=BridgedWarpCPUEnv(learner_device=device,num_envs=kwargs['num_envs'],seed=kwargs['seed'],
                horizon=kwargs['horizon'],learned_ack_power_v392=False,
                strict_host_checks=kwargs.get('strict_host_checks',False),reward_mode=kwargs['reward_mode'])
        else:
            env=original_env(*args,**kwargs)
        world_configs.append(asdict(env.world.params))
        return env

    runner.build_agent=make_agent;runner._make_env=make_env
    algo='matd3' if spec.family=='canonical' else 'fast_matd3_simbav2'
    cli=['--algo',algo,'--use-warp-world','--mode','single_gpu','--device',str(device),
         '--num-envs','8','--replay-steps-per-env','512','--batch-size','128',
         '--outer-steps',str(a.outer_steps),'--warmup-outer-steps','32','--utd','1','--horizon','128',
         '--eval-envs','4','--eval-horizon','128','--eval-interval',str(a.outer_steps),
         '--eval-tail-silent-steps','12','--log-interval','200','--seed',str(a.seed)]
    options=runner.build_parser().parse_args(cli)
    assert options.checkpoint_dir is None
    start=time.perf_counter()
    try:
        summary=runner.run_training_process(options,str(device),a.seed)
    finally:
        runner.build_agent=original_build;runner._make_env=original_env
    agent=agents[0]
    if rows[-1]['critic_updates']!=agent.update_steps:
        row=telemetry(agent,last_batch,last_result)
        row['population']='last sampled training minibatch, not all replay/world states'
        rows.append(row)
    import warp as wp
    report={'schema':'V398_SINGLE_METHOD_REAL_ONLINE','case':a.case,'method':asdict(spec),
            'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            'learner_config':asdict(agent.cfg),'trajectory':rows,'run_summary':asdict(summary),
            'world_configs':world_configs,'wall_s':time.perf_counter()-start,
            'device':str(device),'world_device':str(world_device),'torch':torch.__version__,'warp':wp.__version__,
            'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
            'execution_path':'real_world_same_device' if world_device==device else 'real_cpu_world_cuda_learner_explicit_transfers',
            'sources_sha256':{str(Path(f).relative_to(Path.cwd())):digest(f) for f in sources},
            'strict_fp32':torch.get_float32_matmul_precision()=='highest' and not torch.backends.cuda.matmul.allow_tf32,
            'normalizers_updated_chronologically_online':spec.family=='fast' or spec.obs_norm or spec.center_only or spec.reward_norm,
            'normalizer_frozen_offline':False,
            'online_training':True,'convergence_proven':False,'zero_sync_claim':False,
            'production_default_changed':False,'independent_training_seeds':1,'evaluation_worlds':4}
    temp=a.out.with_suffix(a.out.suffix+'.tmp');temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(a.out);output_lock.unlink()
    print('V398_ONLINE_COMPLETED',a.out,report['wall_s'],flush=True)


if __name__=='__main__':
    main()
