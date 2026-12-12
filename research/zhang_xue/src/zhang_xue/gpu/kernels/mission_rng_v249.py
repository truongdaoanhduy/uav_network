"""Counter-keyed target and sensor random streams for the V240 scene family.

The existing scene bounds are world < 8192, episode < 524287, tick <= 1999,
UAV < 6 and cell < 400. For a fixed master seed, the 64-bit input fields below
are disjoint. The SplitMix64 finalizer permutes those full words, unlike a
32-bit XOR-combined seed and sequential PRNG shared across visible cells.
This is scientific reproducibility, not cryptographic randomness.
"""
from __future__ import annotations

from zhang_xue.gpu.state_v67 import HAS_WARP, wp

if HAS_WARP:
    @wp.func
    def _splitmix64_v249(z: wp.uint64) -> wp.uint64:
        z = (z ^ (z >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
        return z ^ (z >> wp.uint64(31))

    @wp.func
    def _mission_seed_salt_v249(seed: int) -> wp.uint64:
        return _splitmix64_v249(wp.uint64(wp.uint32(seed)) + wp.uint64(0x9E3779B97F4A7C15))

    @wp.func
    def _world_episode_v249(world: int, episode: int) -> wp.uint64:
        return ((wp.uint64(episode) & wp.uint64(0x7FFFF)) << wp.uint64(13)) | (wp.uint64(world) & wp.uint64(0x1FFF))

    @wp.func
    def _sensor_counter_v249(world: int, episode: int, uav: int, tick: int, cell: int) -> wp.uint64:
        return ((_world_episode_v249(world, episode) << wp.uint64(23))
                | ((wp.uint64(tick) & wp.uint64(0x7FF)) << wp.uint64(12))
                | ((wp.uint64(uav) & wp.uint64(0x7)) << wp.uint64(9))
                | (wp.uint64(cell) & wp.uint64(0x1FF)))

    @wp.func
    def _target_counter_v249(world: int, episode: int, cell: int) -> wp.uint64:
        return (wp.uint64(1) << wp.uint64(63)) | (_world_episode_v249(world, episode) << wp.uint64(9)) | (wp.uint64(cell) & wp.uint64(0x1FF))

    @wp.func
    def _sensor_uniform_v249(salt: wp.uint64, world: int, episode: int,
                             uav: int, tick: int, cell: int) -> float:
        word = _splitmix64_v249(_sensor_counter_v249(world, episode, uav, tick, cell) ^ salt)
        return float(word >> wp.uint64(40)) * (1.0 / 16777216.0)

    @wp.func
    def _target_rank_v249(salt: wp.uint64, world: int, episode: int, cell: int, bound: int) -> int:
        counter = _target_counter_v249(world, episode, cell)
        n = wp.uint64(bound)
        # Rejection before taking the remainder avoids modulo bias under the
        # uniform-word model. The first draw is accepted with p > 1 - 2^-55.
        threshold = (wp.uint64(0) - n) % n
        attempt = wp.uint64(0)
        word = _splitmix64_v249(counter ^ salt)
        while word < threshold:
            attempt = attempt + wp.uint64(1)
            word = _splitmix64_v249(counter ^ salt ^ (attempt * wp.uint64(0x9E3779B97F4A7C15)))
        return int(word % n)
