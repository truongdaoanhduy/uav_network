"""V248 regression: a V80 application request must respect its published mask."""
from pathlib import Path
import numpy as np
import pytest
import warp as wp

from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80


CFG = Path(__file__).resolve().parents[1] / "research/zhang_xue/configs/scenario_v241_strict_nonoverlap.yaml"


def put(array, key, value, device):
    values = array.numpy()
    values[key] = value
    wp.copy(array, wp.array(values, dtype=array.dtype, device=device))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_blackout_cannot_enqueue_a_masked_application_request(device):
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    w = WarpParallelMissionV80(GPUWorldV80Params.from_yaml(CFG, envs=1, device=device, seed=44))
    n = w.network
    source, gcs = 0, n.gcs_id
    xyz = w.buffers["positions"].numpy()[0, source]
    ix, iy = np.floor(xyz[:2] / 50.0).astype(int)
    # Inject a controlled outage after warmup: V80 has a valid *local* HELLO
    # route until its deadline even though RF now cannot carry a frame.
    original_blackouts = w.blackout_wp.numpy().copy()
    put(w.blackout_wp, 0, (ix, iy, 120), device)
    w._update_phy()
    for b, val in (("route_hop", gcs), ("route_dist", 1), ("route_expiry", 2_000_000)):
        put(n.data[b], (0, source, gcs), val, device)
    put(n.data["ledger_gen"], (0, source, source, 0), 0, device)
    put(n.data["ledger_pos"], (0, source, source, 0), 1, device)
    w._observe()

    assert int(n.data["now"].numpy()[0]) < 2_000_000
    assert int(n.data["dirty_dest"].numpy()[0, source, gcs]) == 1
    assert int(n.data["radio_alive"].numpy()[0, source]) == 1
    assert float(w.buffers["obs"].numpy()[0, source, 5]) == 0.
    assert float(w.buffers["obs"].numpy()[0, source, 10]) == 1.
    assert w.buffers["mask"].numpy()[0, source].tolist() == [1, 0, 0]
    assert not n.data["gain"].numpy()[0, source].any()

    a = wp.zeros((1, 6, 2), dtype=wp.float32, device=device)
    d = wp.zeros((1, 6), dtype=wp.int32, device=device)
    put(d, (0, source), 1, device)
    seq = int(n.data["next_seq"].numpy()[0])
    w.step(a, d)
    assert int(w.buffers["failed"].numpy()[0]) == 0
    assert int(n.data["next_seq"].numpy()[0]) == seq, "masked GCS request minted a pending application sequence"
    assert not n.data["pending_valid"].numpy()[0, source].any()
    assert int(n._dest_buf.numpy()[0, source]) == -1

    wp.copy(w.blackout_wp, wp.array(original_blackouts, dtype=w.blackout_wp.dtype, device=device))
    w._update_phy()
    put(n.data["route_hop"], (0, source, gcs), gcs, device)
    put(n.data["route_expiry"], (0, source, gcs), 3_500_000, device)
    w._observe()
    assert w.buffers["mask"].numpy()[0, source].tolist() == [1, 1, 0]
    w.step(a, d)
    assert int(n.data["next_seq"].numpy()[0]) == seq + 1
    assert int(n._dest_buf.numpy()[0, source]) == gcs
