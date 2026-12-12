"""Warmup opens real links but cannot leave charged mission airtime at reset."""
import numpy as np
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365


def test_selective_warmup_clears_accounting_without_resetting_protocol(monkeypatch):
    world = make_one_hop_world_v365(envs=2, seed=44, hello_frame_bytes=82, neighbor82_v377=True)
    net = world.network.data
    fields = ('tx_airtime', 'hello_extra_energy_j', 'hello_tx_airtime_us',
              'data_extra_energy_j', 'data_tx_airtime_us', 'rx_decoded_airtime_us',
              'tx_union_airtime_us_v388', 'radio_listen_energy_j')
    protocol = ('now', 'hello_due', 'state', 'deadline', 'route_hop',
                'hello_rx_at_us', 'stats_control_generated_v312')
    snapshot = {}
    launch = world._launch

    def capture(kernel, dim, inputs):
        if kernel.key == '_finalize_reset_v79':
            snapshot.update({key: net[key].numpy().copy() for key in fields + protocol})
        return launch(kernel, dim, inputs)

    monkeypatch.setattr(world, '_launch', capture)
    world.reset(np.array([True, False]))
    assert snapshot['hello_tx_airtime_us'][0].sum() > 0
    for key in fields:
        assert not net[key].numpy()[0].any(), key
        np.testing.assert_array_equal(net[key].numpy()[1], snapshot[key][1])
    for key in protocol:
        np.testing.assert_array_equal(net[key].numpy(), snapshot[key])
    assert net['mission_epoch_us'].numpy()[0] == 600_000
    ledger = decompose_step_energy_v386(world, world.buffers['battery'].numpy().copy(), .1)
    assert ledger['funded_radio_j'] == ledger['drain_j'] == 0.
