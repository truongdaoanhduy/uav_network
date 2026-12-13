"""P3 D1-09: Neighbor82 max power must fail before expensive allocation."""
import pytest
import scripts.gpu.train_one_hop_power_v365 as training

@pytest.mark.parametrize("kwargs", [
    {"max_learned_power_w": 0.5},
    {"max_learned_power_w": 0.10001},
])
def test_neighbor82_2rf_power_cap_is_preflight(monkeypatch, kwargs):
    def must_not_allocate(*args, **kws):
        raise AssertionError("Warp world allocated before invalid RF cap rejected")
    monkeypatch.setattr(training, "make_one_hop_world_v365", must_not_allocate)
    with pytest.raises(ValueError, match="Neighbor82"):
        training.run_one_hop_cpu_v365(
            envs=1, steps=1, batch_size=1, neighbor82_v377=True,
            hello_frame_bytes=82, ack_power_mode="fixed", **kwargs
        )
