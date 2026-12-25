"""Exact-fit production actor cohorts (Kx100 for Val100, 1x1000 for Test1000)."""


def actor_cohorts(states, *, size, episodes, smoke):
    if (not states or episodes < 1 or size % episodes
            or len(states) > size // episodes):
        raise ValueError('Invalid actor/episode cohort dimensions')
    if smoke:
        return list(states) + [states[-1]] * (size // episodes - len(states)), episodes
    if episodes not in (100, 1000, 4000) or size != len(states) * episodes or size > 4000:
        raise ValueError('Production actors require exact-fit Val100 (<=40x100), Test1000 (<=4x1000), or Test4000 (1x4000)')
    return list(states), episodes
