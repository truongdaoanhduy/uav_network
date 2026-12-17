"""Training preflight and byte-equivalent narrow injection for the V421 runner."""
from baselines_clean.replay_capacity_v421 import resolve_boundary_capacity

def preflight_training_v421(args,device):
    if device.type!='cuda' or not args.use_warp_world:return None
    from audit.track3.t4_fp32_memory_preflight_v395 import estimate_track3_fp32,require_free_vram
    budget=estimate_track3_fp32(envs=args.num_envs,T=args.replay_steps_per_env,
        batch=args.batch_size,obs_dim=args.obs_dim,cont_dim=args.cont_dim,q_cap=200,
        boundary_cap=resolve_boundary_capacity(int(args.num_envs),
            int(args.replay_steps_per_env),int(args.boundary_capacity)))
    result=require_free_vram(budget,str(device))
    print('[VRAM preflight]',result,flush=True)
    return result

def make_training_env_v421(**kwargs):
    from baselines_clean.runtime_guards_v421 import make_env_v421
    env=make_env_v421(**kwargs)
    if str(kwargs['device']).startswith('cuda') and hasattr(env,'world'):
        from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
        env.world._launch=NarrowInjectLaunchV421(env.world._launch)
    return env
