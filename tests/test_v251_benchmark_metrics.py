import torch

from scripts.experiments.v249_horizon_benchmark import Policy, TickMetrics


def test_factual_confirmation_does_not_imply_safe_mission_success():
    metrics = TickMetrics(3, "cpu", cells=4)
    metrics.observe(1, torch.tensor([30, 30, 29]), 30, torch.tensor([1, 6, 0]),
                    torch.tensor([False, False, False]), torch.zeros((3, 4), dtype=torch.bool))
    assert metrics.first_factual_full.tolist() == [1, 1, 0]
    assert metrics.first_safe.tolist() == [0, 1, 0]


def test_false_alert_reassertions_and_distinct_cells_count_separately():
    m = TickMetrics(1, "cpu", cells=2)
    for tick, mask in enumerate([[0, 0], [1, 0], [1, 1], [0, 1], [1, 0]], 1):
        m.observe(tick, torch.tensor([0]), 30, torch.tensor([0]), torch.tensor([False]),
                  torch.tensor([mask], dtype=torch.bool))
    assert m.false_rising_events.tolist() == [3]
    assert m.false_prev.sum(-1).tolist() == [1]


def test_sticky_overflow_only_counts_once_per_world():
    m = TickMetrics(2, "cpu", cells=4)
    for tick, stuck in enumerate([[0, 0], [0, 1], [0, 1], [1, 1], [1, 1]], 1):
        m.observe(tick, torch.zeros(2), 30, torch.tensor([0, 0]),
                  torch.tensor(stuck, dtype=torch.bool), torch.zeros((2, 4), dtype=torch.bool))
    assert m.first_overflow.tolist() == [4, 2]
    assert m.overflow_worlds.tolist() == [True, True]


def test_random_policy_prefix_and_explicit_episode_id_shard_reproduce():
    obs = torch.zeros((6, 6, 2))
    large = Policy("random20", 6, "cpu", 44)
    single = Policy("random20", 1, "cpu", 44)
    isolated = Policy("random20", 1, "cpu", 44, world_ids=[4])
    for tick in (0, 1, 19, 20, 40, 60):
        batch = large.action(obs, tick)
        assert torch.equal(batch[0], single.action(obs[:1], tick)[0])
        assert torch.equal(batch[4], isolated.action(obs[:1], tick)[0])
