"""One device, one allocated pool, one wave of independent Val100 cohorts."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path


def cohort_records(rows,slot,size=100):
    selected=rows[slot*size:(slot+1)*size]
    if len(selected)!=size:raise ValueError('Incomplete checkpoint cohort')
    result=[]
    for i,original in enumerate(selected):
        row=dict(original)
        row.update(pool_world_id=slot*size+i,world_id=i,eval_case_id=i)
        result.append(row)
    return result


def request_digest(request):
    return hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()


def run_worker(request):
    import torch
    from scripts.v419_deferred_val100_test1000 import _source_check
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32,resolve_device
    from baselines_clean.unified_e2e_evaluation_v414 import evaluate_vectorized
    from baselines_clean.runtime_guards_v421 import make_env_v421 as _make_env
    from baselines_clean.unified_e2e_agents_v414 import build_agent
    from baselines_clean.v419_actor_bank import sha256_file
    from baselines_clean.v419_deferred_eval_metrics import V419EvalProbe,summarize_episode_rows
    from baselines_clean.evaluation_seed_bank_v420 import seed_bank_id
    from scripts.eval_pool4000.actors import install_batched_actors
    from scripts.eval_pool4000.worlds import prepare_paired_pool
    from scripts.eval_pool4000.case_bank_v421 import obtain_case_snapshot
    from scripts.eval_pool4000.bank_transfer_v421 import restore_bank_snapshot
    from scripts.eval_pool4000.seed_metadata_v421 import PROTOCOL,case_seeds,independent_metadata
    from scripts.eval_pool4000.coordinator import evaluation_source_digest
    bank=request['bank']
    _source_check(bank)
    if request.get('evaluation_source_digest')!=evaluation_source_digest():
        raise ValueError('Worker evaluator implementation differs from coordinator')
    from scripts.eval_pool4000.schedule import POOL_ENVS
    from scripts.eval_pool4000.memory_v421 import pool_capacity
    n=request['allocated_envs']
    size=request.get('cohort_size',100)
    jobs=request['jobs']
    if size!=100 or n!=POOL_ENVS or not 1<=len(jobs)<=n//size:
        raise ValueError('Production pool requires exactly 4000 envs and Val100 cohorts')
    configure_strict_fp32()
    device=resolve_device(request['device'])
    if device.type!='cuda':raise ValueError('Production pool requires CUDA')
    torch.cuda.set_device(device)
    memory_preflight=pool_capacity(int(torch.cuda.mem_get_info(device)[0]),requested_envs=n)
    states=[]
    for job in jobs:
        snap=job['snapshot'];path=Path(job['bank_dir'])/snap['file']
        if sha256_file(path)!=snap['sha256']:raise ValueError('Worker actor SHA256 mismatch')
        state=torch.load(path,map_location='cpu',weights_only=True)
        for key,want in dict(schema='V419_ACTOR_ONLY_1',algo=bank['algo'],seed=44,
                source_digest=bank['source_digest'],vector_step=snap['vector_step'],
                obs_dim=91,cont_dim=5,disc_dim=8).items():
            if state.get(key)!=want:raise ValueError('Worker checkpoint metadata mismatch: '+key)
        if float(state.get('pre_tanh_reg',0.))!=float(bank.get('pre_tanh_reg',0.)):
            raise ValueError('Worker checkpoint pre_tanh_reg mismatch')
        if any(not torch.isfinite(t).all() for t in state['actor_state'].values()):
            raise ValueError('Nonfinite checkpoint actor')
        if state.get('contact_rule','v420')!=bank.get('contact_rule','v420'):
            raise ValueError('Actor-only checkpoint contact rule mismatch')
        states.append(state['actor_state'])
    start=time.perf_counter()
    seed=request['seed']
    protocol=request.get('seed_protocol')
    if protocol not in (None,PROTOCOL):raise ValueError('Unknown evaluation seed protocol')
    def make(count):
        return _make_env(use_warp=True,num_envs=count,obs_dim=91,cont_dim=5,disc_dim=8,
            horizon=1000,device=device,seed=seed,reward_mode='auto',strict_host_checks=False,contact_rule=bank.get('contact_rule','v420'))
    # Build the canonical GPU case bank in an exiting process first. Resident
    # CUDA modules use several GiB on this host; a live second constructor
    # would reserve that startup overhead again after the 4000-world pool.
    snapshot=obtain_case_snapshot(directory=request['seed_bank_dir'],seed=seed,size=size,
        protocol=protocol,device=str(device),horizon=1000,
        evaluator_digest=request['evaluation_source_digest'],contact_rule=bank.get('contact_rule','v420'))
    try:
        pool=make(n)
        from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
        pool.world._launch=NarrowInjectLaunchV421(pool.world._launch)
    except (MemoryError,torch.OutOfMemoryError) as exc:
        raise MemoryError('4000-env evaluation cannot fit the free GPU memory. '
                          'Pool size was not reduced. '+str(exc)) from exc
    identity=restore_bank_snapshot(pool,snapshot)
    del snapshot
    torch.cuda.empty_cache()
    # Padding remains allocated but cannot generate episodes/traffic for metrics.
    pool.wp.to_torch(pool.world.buffers['done'])[len(jobs)*size:].fill_(1)
    agent=build_agent(algo=bank['algo'],share_param=bank['share_param'],num_agents=6,
        obs_dim=91,cont_dim=5,disc_dim=8,device=device,seed=44,num_envs=n,
        xy_geometry=bank['xy_geometry'],tau=bank['tau'],
        pre_tanh_reg=float(bank.get('pre_tanh_reg',0.)))
    install_batched_actors(agent,states+[states[-1]]*(n//size-len(states)),size)
    torch.cuda.synchronize(device)
    init_s=time.perf_counter()-start
    probe_type=V419EvalProbe
    if protocol==PROTOCOL:
        from scripts.eval_pool4000.probe_precision_v421 import PreciseEnergyEvalProbeV421
        probe_type=PreciseEnergyEvalProbeV421
    probe=probe_type(pool)
    started=time.perf_counter()
    try:
        oracle=evaluate_vectorized(agent,pool,horizon=1000,seed=seed,eval_tail_silent_steps=0)
        if oracle['eval_overflow']!=0:raise RuntimeError('MAC overflow in evaluation pool')
        rows=probe.result()['episode_records']
    finally:probe.close()
    if pool.world._launch.sensor_calls!=1000:
        raise RuntimeError('Paired sensor dispatch did not cover the complete horizon')
    torch.cuda.synchronize(device)
    rollout_s=time.perf_counter()-started
    results=[]
    for slot,job in enumerate(jobs):
        records=cohort_records(rows,slot,size)
        for row in records:row['eval_chunk_seed']=seed
        if identity is not None:
            for i,row in enumerate(records):
                row.update(eval_seed=identity['case_seeds'][i],map_sha256=identity['case_map_sha256'][i])
        results.append(dict(vector_step=job['snapshot']['vector_step'],contact_rule=bank.get('contact_rule','v420'),
            actor_sha256=job['snapshot']['sha256'],eval_seed_base=seed,
            requested_episodes=size,paired_seed_bank=True,eval_batch_envs=size,
            seed_bank_id=seed_bank_id(seed,size,size),deterministic=True,
            evaluation_source_digest=request['evaluation_source_digest'],
            metrics=summarize_episode_rows(records),
            chunks=[dict(seed=seed,worlds=size)],
            pool=dict(device=str(device),allocated_envs=n,slot=slot,
                env_first=slot*size+1,env_last=(slot+1)*size,
                cohort_local_sensor_indices=True)))
        if identity is not None:
            results[-1].update(independent_metadata(seed,size,identity['case_map_sha256']))
            from scripts.eval_pool4000.probe_precision_v421 import numeric_protocol
            results[-1]['evaluation_numeric_protocol']=numeric_protocol(canonical=True)
    return dict(schema='V421_POOL_WORKER_1',request_digest=request_digest(request),
        evaluation_source_digest=request['evaluation_source_digest'],
        results=results,allocated_envs=n,active_envs=len(jobs)*size,memory_preflight=memory_preflight,
        initialization_s=init_s,rollout_s=rollout_s,
        reference_bank='GPU_child_to_verified_host_snapshot_before_pool_allocation',
        injection='V421_ZERO_COPY_NARROW_INJECT_EQUIVALENT_1',
        active_env_steps_per_s=len(jobs)*size*1000/rollout_s,
        cuda_free_total_bytes=list(torch.cuda.mem_get_info(device)))


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    if args.output.exists():raise FileExistsError('Refuse to overwrite pool worker output')
    from baselines_clean.v419_actor_bank import _atomic_json
    result=run_worker(json.loads(args.request.read_text()))
    _atomic_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)
    return 0


if __name__=='__main__':
    # Running as a module starts a clean CUDA interpreter for each GPU.
    import sys
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root),str(root/'research/zhang_xue/src'),str(root/'baselines/matd3_masac/src')]
    raise SystemExit(main())
