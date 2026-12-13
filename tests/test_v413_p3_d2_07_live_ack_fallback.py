"""D2-07: legacy fixed ACK inherits currently applied TX power, not YAML snapshot."""
import numpy as np
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386

@pytest.mark.parametrize("device",["cpu","cuda:0"])
def test_legacy_ack_rf_fallback_matches_live_hello(device):
    if device.startswith("cuda") and not wp.is_cuda_available():pytest.skip("Vast only")
    w=make_one_hop_world_v365(envs=1,seed=44,device=device,
                              hello_frame_bytes=82,neighbor82_v377=True)
    n=w.network.data
    w.network.dims.ack_tx_power_w=0.
    w.network.dims.ack_power_control_v392=0
    n["tx_power_current"].fill_(.06)
    for k in ("tx_airtime","hello_tx_airtime_us","data_tx_airtime_us",
              "tx_union_airtime_us_v388","radio_listen_energy_j",
              "hello_extra_energy_j","data_extra_energy_j",
              "ack_extra_energy_j_v392"):
        n[k].zero_()
    n["tx_airtime"].fill_(100)
    n["tx_union_airtime_us_v388"].fill_(100)
    n["hello_tx_airtime_us"].fill_(50)
    w.buffers["step_radio_energy_j"].zero_()
    w.buffers["step_retired_writeoff_j"].zero_()
    # Audit the classifier with synthetic, funded energy equal to 100us TX.
    w._actual_radio_v383=False
    before=w.buffers["battery"].numpy().astype(np.float64)
    result=decompose_step_energy_v386(w,before,None)
    assert result["hello_j"]==pytest.approx(result["ack_j"],rel=1e-6,abs=1e-8)
