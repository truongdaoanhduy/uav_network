"""Every funded radio joule belongs to exactly one reported component."""
from collections import defaultdict
import numpy as np
import pytest
import torch
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386
from scripts.gpu.one_hop_energy_stats_v388 import accumulate_energy_stats_v388
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


@pytest.mark.parametrize("tiny_nominal", [0., 5e-11])
def test_unattributed_radio_is_reported_once(tiny_nominal):
    world = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    net = world.network.data
    for key in ("tx_airtime", "hello_tx_airtime_us", "data_tx_airtime_us",
                "hello_extra_energy_j", "data_extra_energy_j", "radio_listen_energy_j"):
        net[key].zero_()
    net["hello_extra_energy_j"].fill_(tiny_nominal)
    amount = 2. ** -14
    world.buffers["battery"].fill_(1000.)
    world.buffers["step_radio_energy_j"].fill_(amount)
    before = np.full((1, 6), 1000. + amount)
    ledger = decompose_step_energy_v386(world, before, .1)
    assert ledger["hello_j"] == 0.
    assert ledger["unattributed_radio_j"] == pytest.approx(6 * amount)
    sums = defaultdict(float)
    pos = world.buffers["positions"].numpy()[:, :, :2].copy()
    accumulate_energy_stats_v388(world, sums, before, pos, ledger, torch.ones((1, 6), dtype=torch.bool))
    assert sums["energy_radio_unattributed_j"] == pytest.approx(6 * amount)
    assert sums["energy_total_consumed_j"] == pytest.approx(sums["energy_radio_unattributed_j"])
