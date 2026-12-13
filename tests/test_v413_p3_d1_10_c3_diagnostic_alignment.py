"""D1-10: diagnostic contract mirrors the actual reward's C3 local-oracle gate."""
from pathlib import Path
import torch
from scripts.gpu.one_hop_reward_v393 import compose_information_reward_v393

def test_weighted_c3_verified_local_oracle_is_zero():
    x=torch.tensor([8.],dtype=torch.float32)
    z=torch.zeros_like(x)
    r=compose_information_reward_v393(mission=x,oracle_cognitive=x,
        oracle_discovery=z,gcs_information_gain=z,peer_information_gain=z,
        radio_energy_j=z,mac_retry_timeouts=z,failed=None,
        radio_idle_baseline_j=z,mode="weighted_gcs_v394",
        local_weight_v394=.5,gcs_weight_v394=0.,
        cognition_is_gcs_verified=True,discovery_is_gcs_verified=True)
    assert float(r.item())==8.
    source=(Path(__file__).resolve().parents[1]/"scripts/gpu/train_one_hop_power_v365.py").read_text()
    start=source.index("local_info=")
    assert "world.params.c3_gates_cognition_v401 else" in source[start:start+200]
