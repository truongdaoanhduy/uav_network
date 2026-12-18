"""V423 applies closed contact plus the owner-approved V422 MAC correction."""
import torch
from baselines_clean.training_runtime_v421 import make_training_env_v421


def make_world_v423(*, num_envs, horizon, device, seed):
    env=make_training_env_v421(use_warp=True,num_envs=num_envs,obs_dim=91,
        cont_dim=5,disc_dim=8,horizon=horizon,device=torch.device(device),seed=seed,
        reward_mode="auto",strict_host_checks=False,contact_rule="v421_closed")
    activate_fixed_mac_v423(env)
    return env


def activate_fixed_mac_v423(env):
    from baselines_clean.no_route_world_v422 import NoRouteWorldV422
    return NoRouteWorldV422(env.world)


def close_world_v423(env, original_launch=None):
    # CUDA installs a narrow injector outside the contact launch hook. Complete
    # queued work before dropping its descriptors, then unwind known layers.
    if str(env.world.device).startswith("cuda"):
        env.wp.synchronize_device(env.world.device)
    if original_launch is not None:
        env.world._launch=original_launch
    rule=getattr(env.world,"_no_route_world_v422",None)
    if rule is not None:rule.close()
    contact=getattr(env,"_closed_contact_rule_v421",None)
    from scripts.eval_pool4000.narrow_inject_v421 import NarrowInjectLaunchV421
    narrow=env.world._launch
    if isinstance(narrow,NarrowInjectLaunchV421):
        original=narrow.original()
        if original is None:raise RuntimeError("Injection source world was released")
        if contact is not None and not contact.closed:
            expected=contact.wrapped['_launch']
            if original!=expected:
                raise RuntimeError("Restore outer launch hooks before V423 close")
            # WeakMethod() returns an equivalent new bound-method object, but
            # the contact guard deliberately checks exact installed identity.
            original=expected
        env.world._launch=original
        narrow.cache.clear()
    if contact is not None:contact.close()
