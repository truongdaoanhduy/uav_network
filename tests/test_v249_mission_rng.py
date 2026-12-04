"""Regress target/sensor tuple aliasing and evaluate actual Warp counter draws."""
from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")
from zhang_xue.gpu.kernels.mission_rng_v249 import (
    _mission_seed_salt_v249,
    _sensor_counter_v249,
    _sensor_uniform_v249,
    _target_counter_v249,
    _target_rank_v249,
)


@wp.kernel
def _counter_probe(
    keys: wp.array2d(dtype=wp.int32), seed: int,
    counters: wp.array2d(dtype=wp.uint64),
    ranks: wp.array(dtype=wp.int32), draws: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    e, ep = int(keys[i, 0]), int(keys[i, 1])
    u, t, c = int(keys[i, 2]), int(keys[i, 3]), int(keys[i, 4])
    salt = _mission_seed_salt_v249(seed)
    counters[i, 0] = _target_counter_v249(e, ep, c)
    counters[i, 1] = _sensor_counter_v249(e, ep, u, t, c)
    ranks[i] = _target_rank_v249(salt, e, ep, c, 397)
    draws[i] = _sensor_uniform_v249(salt, e, ep, u, t, c)


def _probe(keys, seed=44, device="cpu"):
    count = len(keys)
    keys = wp.array(keys, dtype=wp.int32, device=device)
    counters = wp.zeros((count, 2), dtype=wp.uint64, device=device)
    ranks = wp.zeros(count, dtype=wp.int32, device=device)
    draws = wp.zeros(count, dtype=wp.float32, device=device)
    wp.launch(_counter_probe, count, [keys, seed, counters, ranks, draws], device=device)
    return counters.numpy(), ranks.numpy(), draws.numpy()


def test_old_xor_alias_is_separated_and_source_named_streams_repeat():
    assert ((150 * 2654435761) ^ (517 * 11939)) & 0xFFFFFFFF == (
        (383 * 2654435761) ^ (178 * 11939)
    ) & 0xFFFFFFFF
    keys = np.array([(150, 517, 0, 1, 53), (383, 178, 0, 1, 53)], dtype=np.int32)
    counters, ranks, draws = _probe(keys)
    assert len(set(counters.flat)) == 4
    assert draws[0] != draws[1]
    assert np.all((ranks >= 0) & (ranks < 397))
    counters_2, ranks_2, draws_2 = _probe(keys[::-1].copy())
    np.testing.assert_array_equal(counters, counters_2[::-1])
    np.testing.assert_array_equal(ranks, ranks_2[::-1])
    np.testing.assert_array_equal(draws, draws_2[::-1])
    assert not np.array_equal(draws, _probe(keys, seed=45)[2])
    # Sensor common random numbers do not depend on whether other cells
    # entered the batch, as occurs under policy-dependent visibility/cooldown.
    np.testing.assert_array_equal(draws[1:], _probe(keys[1:])[2])


def test_key_bits_cover_contract_maxima_and_each_sensor_axis():
    e, ep, u, t, c = 8191, 524286, 5, 1999, 399
    keys = np.array([
        (e, ep, u, t, c), (e - 1, ep, u, t, c),
        (e, ep - 1, u, t, c), (e, ep, u - 1, t, c),
        (e, ep, u, t - 1, c), (e, ep, u, t, c - 1),
    ], dtype=np.int32)
    counters, ranks, draws = _probe(keys)
    assert len(set(counters[:, 1])) == len(keys)
    assert set(counters[:, 0]).isdisjoint(counters[:, 1])
    assert np.all((draws >= 0) & (draws < 1))
    assert np.all((ranks >= 0) & (ranks < 397))


def test_counter_draws_cuda_cpu_bit_parity():
    if not wp.is_cuda_available():
        pytest.skip("CUDA not available")
    keys = np.array([(150, 517, 0, 1, 53), (383, 178, 5, 1999, 399)], dtype=np.int32)
    for host, cuda in zip(_probe(keys), _probe(keys, device="cuda:0")):
        np.testing.assert_array_equal(host, cuda)
