"""D3-06: legacy RadioListenWorld V345 C3 gate uses a real cache, not a missing key."""
from dataclasses import replace
import torch
import warp as wp
from scripts.gpu.radio_listen_world_v345 import make_radio_energy_world_v345
from zhang_xue.gpu.mission_v288 import apply_zhang_reward_v288

def test_v345_c3_cached_reward_cpu_finite():
    w=make_radio_energy_world_v345(envs=1,seed=44)
    w.params=replace(w.params,c3_gates_cognition_v401=True)
    apply_zhang_reward_v288(w)
    assert "gcs_tp_active_pre_reward_v407" not in w.buffers
    assert "gcs_ds_cache_v407" in w.buffers
    assert bool(torch.isfinite(wp.to_torch(w.buffers["reward"])).all())
