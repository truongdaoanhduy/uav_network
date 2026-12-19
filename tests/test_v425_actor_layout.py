"""Val100 and Test1000 use exact-fit production cohorts (Kx100 and 1x1000)."""
import pytest


@pytest.mark.parametrize('episodes, actors, size', [
    (100, 2, 200),
    (100, 20, 2000),
    (100, 40, 4000),
    (1000, 1, 1000),
    (1000, 4, 4000),
])
def test_production_actor_groups_use_exact_fit_cohorts(episodes, actors, size):
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states = [object() for _ in range(actors)]
    grouped, cohort = actor_cohorts(states, size=size, episodes=episodes, smoke=False)
    assert (len(grouped), cohort) == (actors, episodes)
    assert all(a is b for a, b in zip(grouped, states))


@pytest.mark.parametrize('episodes, actors, size', [
    (100, 2, 4000),
    (1000, 1, 4000),
    (100, 41, 4100),
    (50, 2, 100),
])
def test_production_actor_groups_reject_padded_or_oversized_cohorts(episodes, actors, size):
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states = [object() for _ in range(actors)]
    with pytest.raises(ValueError):
        actor_cohorts(states, size=size, episodes=episodes, smoke=False)


def test_reduced_smoke_keeps_its_explicit_small_actor_layout():
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states = [object(), object()]
    grouped, cohort = actor_cohorts(states, size=8, episodes=4, smoke=True)
    assert grouped == states
    assert cohort == 4
