"""Fixed 4000-world Eval preflight. Never shrink the requested case pool."""
from scripts.eval_pool4000.schedule import POOL_ENVS,VAL_EPISODES


def pool_capacity(free_bytes,*,requested_envs=POOL_ENVS):
    from zhang_xue.gpu.layout_v67 import backing_bytes_per_environment_v67
    if type(free_bytes) is not int or free_bytes<0:
        raise ValueError('Free GPU memory must be nonnegative integer bytes')
    if (type(requested_envs) is not int or not VAL_EPISODES<=requested_envs<=POOL_ENVS
            or requested_envs%VAL_EPISODES):
        raise ValueError('Requested pool must contain complete Val100 cohorts up to 4000')
    # Original Q=200 remains scientific configuration; do not trim packet queues.
    per_env=backing_bytes_per_environment_v67(6,20,q_cap=200)
    reserve=4*1024**3
    budget=max(0,int(free_bytes*.9)-reserve)
    known=per_env*(requested_envs+1)  # Pool plus the scalar seed-bank reference.
    if known>budget:
        raise MemoryError(f'{requested_envs}-env Val100 pool needs {known} known network bytes; '
                          f'free={free_bytes}, safe known budget={budget}. GPU may be busy; '
                          'pool size and Q=200 were not reduced.')
    return dict(allocated_envs=requested_envs,queue_capacity=200,
        checkpoints_per_gpu=requested_envs//VAL_EPISODES,reserve_bytes=reserve,
        planned_known_bytes=known,safe_known_budget_bytes=budget,
        raw_free_bytes=free_bytes,note='Network-only estimate plus reserve; not a full fit guarantee')
