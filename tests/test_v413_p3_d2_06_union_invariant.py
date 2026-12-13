"""D2-06: mode-2 TX airtime needs a nonzero TX-union interval."""
import pytest
import warp as wp
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from zhang_xue.gpu.kernels.radio_energy_v383 import (
    validate_radio_energy_v383, debit_actual_radio_v383,
)

@pytest.mark.parametrize("path", ["production_validate", "legacy_atomic"])
def test_positive_tx_airtime_zero_union_fails_closed(path):
    w = make_one_hop_world_v365(envs=1, seed=44, device="cpu",
        hello_frame_bytes=82, neighbor82_v377=True, horizon=10)
    n=w.network
    assert n.dims.route_mode==2
    n.data["radio_alive"].fill_(1)
    n.data["overflow"].zero_()
    for k in ("tx_airtime","hello_tx_airtime_us","data_tx_airtime_us",
              "tx_union_airtime_us_v388"):
        n.data[k].zero_()
    wp.to_torch(n.data["tx_airtime"])[0,0]=1000
    wp.to_torch(n.data["hello_tx_airtime_us"])[0,0]=1000
    w.buffers["battery"].fill_(100)
    w.buffers["battery_comp"].zero_()
    w.buffers["step_blocked"].zero_()
    if path=="production_validate":
        w._launch(validate_radio_energy_v383,(1,6),[
            n.state,n.dims,w.buffers["battery"],w.buffers["step_blocked"],
            w.buffers["step_radio_req_j"],w.buffers["step_listen_req_j"],1.0,
            float(w.pa_dc_w),0.2,0.25])
    else:
        w._launch(debit_actual_radio_v383,(1,6),[
            n.state,n.dims,w.buffers["battery"],w.buffers["battery_comp"],
            w.buffers["step_blocked"],w.buffers["step_radio_energy_j"],1.0,
            float(w.pa_dc_w),0.2,0.25])
    assert int(n.data["overflow"].numpy()[0])!=0
    assert float(w.buffers["battery"].numpy()[0,0])==100.0
