from pathlib import Path
import pytest
import torch

from uav_network.algorithms.baselines.canonical_continuous import CanonicalContinuousMATD3
from uav_network.algorithms.baselines.matd3_actor_bn import MATD3ActorBN
from uav_network.algorithms.configuration.loader import load_learner_config


def make(cls):
    cfg = load_learner_config(Path('configs/learners/v85_canonical_matd3_masac_baseline.yaml'))
    return cls(cfg, 16, 96)


@pytest.fixture
def pair():
    torch.manual_seed(44)
    plain = make(CanonicalContinuousMATD3)
    torch.manual_seed(44)
    bn = make(MATD3ActorBN)
    return plain, bn


def obs(n):
    x = torch.randn(n, 6, 16)
    x[..., 9] = 1
    return x


def batch(n):
    x, y = obs(n), obs(n)
    return dict(observation=x, next_observation=y, state=x.flatten(1), next_state=y.flatten(1),
                continuous=torch.rand(n, 6, 2) * 2 - 1, reward=torch.rand(n),
                terminated=torch.zeros(n))


def test_actor_only_and_initialization(pair):
    plain, bn = pair
    for a, b in zip(plain.actors, bn.actors):
        for i, j in [(0, 0), (2, 2), (4, 5)]:
            assert torch.equal(a[i].weight, b[j].weight)
            assert torch.equal(a[i].bias, b[j].bias)
        assert isinstance(b[-2][0], torch.nn.BatchNorm1d)
        assert b[-2][1].factor == 1 / 16
    for q in ("critics_q1", "critics_q2"):
        assert all(torch.equal(x, y) for x, y in zip(getattr(plain, q).parameters(),
                                                    getattr(bn, q).parameters()))


def test_train_eval_stats_and_checkpoint(pair, tmp_path):
    plain, bn = pair
    assert "actor_loss" not in bn.update(batch(4))
    assert all(a[-2][0].num_batches_tracked == 0 for a in bn.actors)
    assert "actor_loss" in bn.update(batch(4))
    assert all(a[-2][0].num_batches_tracked == 1 for a in bn.actors)
    assert not bn.target_actors.training
    x = obs(1)
    bn.start_eval_diagnostics()
    before = bn.act_batch(x, deterministic=True, return_tensors=True).continuous
    d = bn.end_eval_diagnostics()
    assert d["target_buffers_equal"] and d["bn_num_batches"] == [1] * 6
    assert d["live_axes"] == 12 and d["nonfinite"] == 0
    dst = tmp_path / "bn.pt"
    bn.save(dst)
    loaded = MATD3ActorBN.load(dst)
    after = loaded.act_batch(x, deterministic=True, return_tensors=True).continuous
    assert torch.equal(before, after)
    assert loaded.updates == 2
    with pytest.raises(ValueError, match="checkpoint format"):
        CanonicalContinuousMATD3.load(dst)
    plain.save(dst)
    CanonicalContinuousMATD3.load(dst)
    with pytest.raises(ValueError, match="checkpoint format"):
        MATD3ActorBN.load(dst)


def test_single_row_actor_update_rejected_without_mutation(pair):
    _, bn = pair
    bn.update(batch(4))
    with pytest.raises(ValueError, match="at least two"):
        bn.update(batch(1))
    assert bn.updates == 1
