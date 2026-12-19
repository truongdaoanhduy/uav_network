"""Val100 and Test1000 must use the declared identical 40x100 Actor path."""
import pytest


@pytest.mark.parametrize('episodes, actors', [(100, 2), (1000, 1), (1000, 4)])
def test_production_actor_groups_preserve_case_to_actor_assignment(episodes, actors):
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states = [object() for _ in range(actors)]
    grouped, cohort = actor_cohorts(states, size=4000, episodes=episodes, smoke=False)
    assert (len(grouped), cohort) == (40, 100)
    for actor_index, state in enumerate(states):
        begin = actor_index*episodes//100
        assert all(item is state for item in grouped[begin:begin+episodes//100])
    assert all(item is states[-1] for item in grouped[actors*episodes//100:])


def test_reduced_smoke_keeps_its_explicit_small_actor_layout():
    from scripts.eval_pool4000.actor_layout_v425 import actor_cohorts
    states = [object(), object()]
    grouped, cohort = actor_cohorts(states, size=8, episodes=4, smoke=True)
    assert grouped == states
    assert cohort == 4
