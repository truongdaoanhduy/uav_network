"""Keep production inference at 40x100 for both Val100 and Test1000."""


def actor_cohorts(states, *, size, episodes, smoke):
    if (not states or episodes < 1 or size % episodes
            or len(states) > size//episodes):
        raise ValueError('Invalid actor/episode cohort dimensions')
    if smoke:
        return states+[states[-1]]*(size//episodes-len(states)), episodes
    if size != 4000 or episodes not in (100, 1000):
        raise ValueError('Production actors require pool4000 and Val100/Test1000')
    # A Test1000 actor occupies ten adjacent 100-row groups. Case order and
    # selected records stay unchanged; only the batched forward shape is fixed.
    grouped = [state for state in states for _ in range(episodes//100)]
    return grouped+[states[-1]]*(40-len(grouped)), 100
