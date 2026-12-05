"""P02 opt-in full-state checkpointing for a frozen Warp CTDE baseline.

Only primitives + torch tensors in the bundle, so it can be loaded with weights_only=True.
No changes to the existing 30 algorithm Python files or any canonical YAML.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import hashlib
import os
import random
import tempfile

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''):h.update(block)
    return h.hexdigest()

def run_identity(args, *, runner_path, scenario_path, learner_path, model_path=None, device_name=None):
    return {
      "algorithm":str(args.algorithm),
      "baseline_mode":str(args.baseline_mode),
      "replay_action_mode":str(args.replay_action_mode),
      "envs":int(args.envs),
      "batch_size":int(args.batch_size),
      "replay_capacity":int(args.replay_capacity),
      "updates_per_step":int(args.updates_per_step),
      "learning_starts":int(args.learning_starts),
      "log_interval":int(args.log_interval),
      "target_episodes":int(getattr(args,"target_episodes",0)),
      "seed":int(args.seed),
      "world_device":str(args.world_device),
      "learner_device":str(args.learner_device),
      "shield_penalty_lambda":float(args.shield_penalty_lambda),
      "strict_braking_terminate":bool(args.strict_braking_terminate),
      "horizon":None if args.horizon is None else int(args.horizon),
      "scenario_set":list(args.scenario_set),
      "scenario_sha256":file_sha(scenario_path),
      "learner_yaml_sha256":file_sha(learner_path),
      "runner_sha256":file_sha(runner_path),
      "helper_sha256":file_sha(Path(__file__)),
      "canonical_algorithm_sha256":file_sha(model_path) if model_path else None,
      "device_name":str(device_name),
      "uniform_warmup_transitions":int(args.uniform_warmup_transitions),
      "eval_interval":int(args.eval_interval),
      "validation_episodes":int(args.validation_episodes),
      "validation_seed":int(args.validation_seed),
      "eval_seed":int(args.eval_seed),
      "eval_episodes":int(args.eval_episodes),
      "checkpoint_interval":int(args.checkpoint_interval),
      "save_checkpoint_path":str(args.save_checkpoint) if args.save_checkpoint else None,
    }

def assert_resume_compatible(saved, current):
    if not isinstance(saved, dict) or not isinstance(current, dict):
        raise ValueError("P02 resume requires a complete identity dictionary")
    diffs={k:(saved.get(k,'<MISSING>'),current.get(k,'<MISSING>'))
           for k in sorted(set(saved)|set(current))
           if saved.get(k,'<MISSING>')!=current.get(k,'<MISSING>')}
    if diffs:raise ValueError("P02 resume fail-closed: incompatible frozen training contract "+repr(diffs))

def validation_rank(out):
    m=out['metrics']
    # V230 uses full25_success; frozen V157 retains full15_success.
    successes=[k for k in m if k.startswith('full') and k.endswith('_success')]
    if len(successes) != 1:
        raise ValueError('Expected exactly one fullN_success metric for validation')
    return tuple(float(m[k]['mean']) for k in
        (successes[0],'gcs_delivery_pct','team_coverage_pct','return'))

def uniform_warmup_action(obs):
    import torch
    from uav_network.algorithms.core.action_types import Action
    from uav_network.algorithms.baselines.canonical_continuous import event_driven_comm_action_torch
    if obs.ndim!=3 or obs.shape[1]!=6 or obs.shape[2]<11:
        raise ValueError("Warmup requires encoded local observations (E,6,D>=11)")
    # Only local 'alive' flag; destination stays the existing zero-oracle deterministic policy.
    alive=(obs[...,9:10]>0.5).to(dtype=torch.float32)
    motion=torch.empty((*obs.shape[:2],2),device=obs.device,dtype=torch.float32).uniform_(-1.0,1.0)
    return Action((motion*alive).contiguous(),event_driven_comm_action_torch(obs))

def capture_rng():
    import numpy as np
    import torch
    n=np.random.get_state()
    return {
        "torch_cpu":torch.get_rng_state().clone(),
        "torch_cuda_all":[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        "python_random":random.getstate(),
        # Torch-only numeric payload: torch.load(..., weights_only=True) can read it safely.
        "numpy_random":{
            "generator":str(n[0]),
            "keys":torch.from_numpy(n[1].astype(np.int64).copy()),
            "pos":int(n[2]),"has_gauss":int(n[3]),"cached_gaussian":float(n[4]),
        },
    }

def restore_rng(rng):
    import numpy as np
    import torch
    if "numpy_random" not in rng:
        raise ValueError("P02.1 full-state resume needs NumPy RNG (older P02 snapshot not compatible)")
    torch.set_rng_state(rng['torch_cpu'])
    if torch.cuda.is_available() and rng['torch_cuda_all']:
        if len(rng['torch_cuda_all'])!=torch.cuda.device_count():
            raise ValueError("P02 resume CUDA RNG device-count mismatch")
        torch.cuda.set_rng_state_all(rng['torch_cuda_all'])
    random.setstate(rng['python_random'])
    n=rng['numpy_random']
    np.random.set_state((n['generator'],n['keys'].cpu().numpy().astype(np.uint32),
                         int(n['pos']),int(n['has_gauss']),float(n['cached_gaussian'])))

@contextmanager
def isolated_rng():
    old=capture_rng()
    try:yield
    finally:restore_rng(old)

def capture_replay(b):
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    if isinstance(b,CudaCompactReplay):
        from scripts.gpu.v201_compact_replay_state import capture_compact_ring
        return capture_compact_ring(b)
    return {"capacity":int(b.capacity),"index":int(b.index),"size":int(b.size),
            "rng":b.rng.get_state().detach().cpu().clone(),
            "fields":{k:v[:b.size].detach().cpu().clone() for k,v in b.data.items()}}

def restore_replay(b,record):
    import torch
    from scripts.gpu.v196_cuda_compact_replay import CudaCompactReplay
    if isinstance(b,CudaCompactReplay):
        from scripts.gpu.v201_compact_replay_state import restore_compact_ring
        return restore_compact_ring(b,record)
    if record.get('format')=='V201_CUDA_COMPACT_RING_V1':
        raise ValueError('Compact replay snapshot requires compact replay backend')
    if int(record['capacity'])!=int(b.capacity):
        raise ValueError("P02 replay capacity differs")
    size,index=int(record['size']),int(record['index'])
    if not 0<=size<=b.capacity or not 0<=index<b.capacity:
        raise ValueError("P02 replay ring index or size invalid")
    if set(record['fields'])!=set(b.data):raise ValueError("P02 replay schema mismatch")
    for name,dst in b.data.items():
        source=record['fields'][name]
        if tuple(source.shape)!=(size,*dst.shape[1:]) or source.dtype!=dst.dtype:
            raise ValueError("P02 replay shape/dtype mismatch for "+name)
    for name,dst in b.data.items():
        dst[:size].copy_(record["fields"][name])
    b.size,b.index=size,index
    b.rng.set_state(record['rng'].cpu())  # torch.Generator.set_state requires CPU ByteTensor even for CUDA generator

def capture_warp(world):
    import warp as wp
    return {"mission":{k:wp.to_torch(v).detach().cpu().clone() for k,v in world.buffers.items()},
            "network":{k:wp.to_torch(v).detach().cpu().clone() for k,v in world.network.data.items()},
            "destination":wp.to_torch(world.network._dest_buf).detach().cpu().clone()}

def restore_warp(world,record):
    import warp as wp
    for which,dst_map in (("mission",world.buffers),("network",world.network.data)):
        if set(record[which])!=set(dst_map):
            raise ValueError("P02 world state schema mismatch: "+which)
        for name,arr in dst_map.items():
            dst=wp.to_torch(arr)
            src=record[which][name]
            if tuple(dst.shape)!=tuple(src.shape) or dst.dtype!=src.dtype:
                raise ValueError("P02 Warp state shape/dtype mismatch: "+which+"/"+name)
    dest=wp.to_torch(world.network._dest_buf)
    if dest.shape!=record['destination'].shape or dest.dtype!=record['destination'].dtype:
        raise ValueError("P02 network destination buffer mismatch")
    for which,dst_map in (("mission",world.buffers),("network",world.network.data)):
        for name,arr in dst_map.items():
            dst=wp.to_torch(arr)
            dst.copy_(record[which][name].to(device=dst.device))
    dest.copy_(record['destination'].to(device=dest.device))
    wp.synchronize_device(world.device)

def capture_episode_tracker(tracker):
    import torch
    return {"num_envs":tracker.num_envs,
            "running_return":torch.as_tensor(tracker.running_return.copy()),
            "running_length":torch.as_tensor(tracker.running_length.copy()),
            "records":{k:list(vals) for k,vals in tracker.records.items()}}

def restore_episode_tracker(tracker,record):
    if tracker.num_envs!=record['num_envs'] or set(tracker.records)!=set(record['records']):
        raise ValueError("P02 episode tracker schema/size mismatch")
    tracker.running_return[:]=record['running_return'].numpy()
    tracker.running_length[:]=record['running_length'].numpy()
    tracker.records={k:list(v) for k,v in record['records'].items()}

def _atomic_torch_save(data,path):
    import torch
    dst=Path(path)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+".partial")
    try:
        torch.save(data,tmp)
        os.replace(tmp,dst)
    finally:
        tmp.unlink(missing_ok=True)

def save_model_atomic(learner,path):
    dst=Path(path)
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+".partial")
    try:
        learner.save(tmp)
        os.replace(tmp,dst)
    finally:
        tmp.unlink(missing_ok=True)

def save_full_state(path, *, identity, learner, world, replay, tracker, gpu_totals,
                    vector_step, result, previous_totals, previous_step, last_record,
                    best_rank, best_checkpoint):
    import torch
    import warp as wp
    if int(vector_step)<0:raise ValueError("Invalid vector step")
    # Serialize reference-learner's optimizer/twin Q/target state without modifying source.
    with tempfile.TemporaryDirectory(prefix='p02_learner_pack_') as d:
        mod=Path(d)/'canonical_model.pt'
        learner.save(mod)
        learner_state=torch.load(mod,map_location='cpu',weights_only=True)
    wp.synchronize_device(world.device)
    state={"p02_format":2,"identity":identity,"vector_step":int(vector_step),
           "learner_state":learner_state,"world_state":capture_warp(world),
           "replay_state":capture_replay(replay),"tracker":capture_episode_tracker(tracker),
           "gpu_totals":gpu_totals.detach().cpu().clone(),
           "previous_logged_totals":list(previous_totals),
           "previous_logged_step":int(previous_step),
           "last_record":last_record,"result":result,
           "best_rank":None if best_rank is None else list(best_rank),
           "best_checkpoint":str(best_checkpoint) if best_checkpoint else None,
           "rng":capture_rng()}
    _atomic_torch_save(state,path)
    return {"path":str(path),"step":int(vector_step),"size_bytes":Path(path).stat().st_size}

def read_full_state(path,identity):
    import torch
    path=Path(path)
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(bundle,dict) or bundle.get('p02_format')!=2:
        raise ValueError("P02 resume requires a complete P02 run-state checkpoint, not a model-only .pt file")
    assert_resume_compatible(bundle['identity'],identity)
    return bundle

def apply_full_state(bundle, *, learner_cls, device, world, replay, tracker, gpu_totals):
    import torch
    # Do not edit algorithm classes: their official load() restores optimizer and alpha.
    with tempfile.TemporaryDirectory(prefix='p02_learner_restore_') as d:
        p=Path(d)/'full_model.pt'
        torch.save(bundle['learner_state'],p)
        learner=learner_cls.load(p,device=device)
    restore_warp(world,bundle['world_state'])
    restore_replay(replay,bundle['replay_state'])
    restore_episode_tracker(tracker,bundle['tracker'])
    if tuple(gpu_totals.shape)!=tuple(bundle['gpu_totals'].shape):
        raise ValueError("P02 totals schema mismatch")
    gpu_totals.copy_(bundle['gpu_totals'].to(gpu_totals.device))
    # Restore RNG last; allocations and constructors may consume RNG.
    restore_rng(bundle['rng'])
    return learner
