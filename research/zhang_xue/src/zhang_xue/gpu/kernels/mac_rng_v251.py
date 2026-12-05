"""MAC reset keys and deterministic 64-bit draws, separate from mission sensing."""
from zhang_xue.gpu.state_v67 import HAS_WARP, wp


if HAS_WARP:
    _INCREMENT = wp.constant(wp.uint64(0x9E3779B97F4A7C15))
    _MIX1 = wp.constant(wp.uint64(0xBF58476D1CE4E5B9))
    _MIX2 = wp.constant(wp.uint64(0x94D049BB133111EB))
    _DOMAIN = wp.constant(wp.uint64(0x4d41435f76323531))

    @wp.func
    def _mac_mix_v251(value: wp.uint64) -> wp.uint64:
        x = (value ^ (value >> wp.uint64(30))) * _MIX1
        x = (x ^ (x >> wp.uint64(27))) * _MIX2
        return x ^ (x >> wp.uint64(31))

    @wp.func
    def mac_reset_key_v251(seed: int, e: int, r: int, episode: int) -> wp.uint64:
        # Injective within one run: 32 episode bits, 27 world bits, 5 radio bits.
        key = (wp.uint64(wp.uint32(episode)) << wp.uint64(32)) | (wp.uint64(e) << wp.uint64(5)) | wp.uint64(r)
        # Diffuse seed bits across the full state before XORing the packed key.
        # XORing the raw seed permutes radio/world keys for nearby seeds.
        seed_domain = _mac_mix_v251(wp.uint64(wp.uint32(seed)) ^ _DOMAIN)
        return _mac_mix_v251(key ^ seed_domain)

    @wp.func
    def mac_next_state_v251(state: wp.uint64) -> wp.uint64:
        return state + _INCREMENT

    @wp.func
    def mac_draw_v251(state: wp.uint64) -> wp.uint32:
        return wp.uint32(_mac_mix_v251(state) >> wp.uint64(32))
