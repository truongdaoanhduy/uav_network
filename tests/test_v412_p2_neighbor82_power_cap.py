"""D1-04 D2-04: direct Neighbor82 V80 params must enforce 100mW ACK/GCS RF cap."""
from dataclasses import replace
import pytest
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


@pytest.mark.parametrize("field",["ack_power_w_v373","gcs_hello_power_w_v373"])
def test_direct_params_validate_rejects_500mw_in_neighbor82(field):
    world=make_one_hop_world_v365(envs=1,seed=44,device="cpu",
        hello_frame_bytes=82,neighbor82_v377=True,horizon=12)
    p=replace(world.params,**{field:0.5})
    with pytest.raises(ValueError,match="100mW|0.1 W|0.1W"):
        p.validate()


def test_legacy_dsdv_retains_500mw_ablation():
    world=make_one_hop_world_v365(envs=1,seed=44,device="cpu",
        hello_frame_bytes=90,neighbor82_v377=False,horizon=12)
    # DSDV research power ablation is outside Neighbor82 physical cap.
    replace(world.params,ack_power_w_v373=0.5,gcs_hello_power_w_v373=0.5).validate()
