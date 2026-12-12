"""Near-empty battery RX listen credit cannot refund decoded RX premium."""
import numpy as np
import torch
from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import funded_idle_baseline_v386


def test_partial_radio_debit_exemption_is_proportional_to_idle_only():
    w=make_one_hop_world_v365(envs=1,hello_frame_bytes=82,neighbor82_v377=True,
        rx_power_w=.5,idle_power_w=.2)
    n=w.network.data
    n['tx_airtime'].fill_(0)
    # Complete the zero-TX fixture for V388's independently measured union.
    if 'tx_union_airtime_us_v388' in n:n['tx_union_airtime_us_v388'].zero_()
    n['rx_decoded_airtime_us'].fill_(600_000)
    # Requested listen=.2 +(.5-.2)*.6=.38J; actual paid 10%.
    n['radio_listen_energy_j'].fill_(.038)
    mask=torch.ones((1,6),dtype=torch.bool)
    credit=funded_idle_baseline_v386(w,mask,.2)
    np.testing.assert_allclose(credit.item(),6*.020,atol=1e-5)
    assert credit.item()<6*.038
