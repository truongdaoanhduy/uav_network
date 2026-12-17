"""Budget changes checkpoint placement; the Val100 case bank stays fixed."""
import pytest


def test_3060_budget_uses_complete_val100_cohorts_and_keeps_original_queue():
    from scripts.eval_pool4000.memory_v421 import pool_capacity
    budget=pool_capacity(12*1024**3)
    assert budget['allocated_envs']==4000
    assert budget['allocated_envs']%100==0
    assert budget['queue_capacity']==200
    assert budget['planned_known_bytes']<=budget['safe_known_budget_bytes']
    assert budget['reserve_bytes']>=4*1024**3
    assert pool_capacity(24*1024**3)['allocated_envs']==4000


def test_busy_gpu_fails_before_scheduling_any_checkpoint():
    from scripts.eval_pool4000.memory_v421 import pool_capacity
    with pytest.raises(MemoryError,match='Val100|free|busy'):
        pool_capacity(2*1024**3)


def test_different_gpu_capacities_cover_every_checkpoint_once_in_order():
    from scripts.eval_pool4000.schedule import plan_assignments
    plan=plan_assignments(15,[0,1],pool_envs={0:300,1:500})
    assert [(x.wave,x.gpu,x.first_checkpoint,x.checkpoint_count,x.allocated_envs) for x in plan]==[
        (0,0,0,3,300),(0,1,3,5,500),(1,0,8,3,300),(1,1,11,4,500)]
    assert [i for x in plan for i in range(x.first_checkpoint,x.first_checkpoint+x.checkpoint_count)]==list(range(15))
    assert all(x.episodes_per_checkpoint==100 for x in plan)


@pytest.mark.parametrize('capacity',[0,99,101,4100,True])
def test_scheduler_rejects_partial_or_invalid_checkpoint_cohorts(capacity):
    from scripts.eval_pool4000.schedule import plan_assignments
    with pytest.raises(ValueError):plan_assignments(1,[0],pool_envs={0:capacity})


def test_default_4000_pool_assigns_at_most_40_checkpoints_per_gpu():
    from scripts.eval_pool4000.schedule import plan_assignments
    plan=plan_assignments(81,[0,1])
    assert [(x.wave,x.gpu,x.first_checkpoint,x.checkpoint_count,x.allocated_envs) for x in plan]==[
        (0,0,0,40,4000),(0,1,40,40,4000),(1,0,80,1,4000)]
    assert plan[0].env_range(39)==(3901,4000)


def test_insufficient_free_memory_does_not_silently_shrink_4000_pool():
    from scripts.eval_pool4000.memory_v421 import pool_capacity
    with pytest.raises(MemoryError,match='4000'):
        pool_capacity(7*1024**3)


def test_pool4000_backend_accepts_cuda_and_rejects_cpu():
    from types import SimpleNamespace
    from scripts.eval_pool4000.coordinator import pool_enabled
    assert pool_enabled(SimpleNamespace(eval_backend='pool4000',device='cuda:0'))
    with pytest.raises(ValueError,match='CUDA'):
        pool_enabled(SimpleNamespace(eval_backend='pool4000',device='cpu'))
