"""V424 experiment entrypoint, staged from the verified V423 runtime."""
from baselines_clean.runtime_v423 import make_world_v423, close_world_v423


def make_world_v424(*, e_max_j=None, battery_drain_enabled=False,
                    continuous_aoi_penalty_w=0.0, lambda_b=0.0, w_aoi=0.0, **kwargs):
    from baselines_clean.unified_e2e_common_v414 import configure_strict_fp32
    from baselines_clean.scenario_rule_v424 import ScenarioRuleV424
    configure_strict_fp32()
    env = make_world_v423(**kwargs)
    env._scenario_rule_v424 = ScenarioRuleV424(
        env.world, e_max_j=e_max_j, battery_drain_enabled=battery_drain_enabled,
        continuous_aoi_penalty_w=continuous_aoi_penalty_w,
        lambda_b=lambda_b, w_aoi=w_aoi)
    return env


def close_world_v424(env):
    if str(env.world.device).startswith('cuda'):
        env.wp.synchronize_device(env.world.device)
    rule = getattr(env, '_scenario_rule_v424', None)
    if rule is not None:
        rule.close()
    close_world_v423(env)
