"""Owner-selected full boundary storage; explicit positive sizes retain legacy layouts."""
def resolve_boundary_capacity(num_envs,steps_per_env,requested=0):
    if any(type(x) is not int for x in (num_envs,steps_per_env,requested)):
        raise TypeError('Replay capacities must be integers')
    if num_envs<1 or steps_per_env<2 or requested<0:
        raise ValueError('Replay needs positive envs, at least two time rows and nonnegative boundary capacity')
    return num_envs*steps_per_env if requested==0 else max(num_envs,requested)
