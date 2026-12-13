"""Energy retirement must retain the Kahan residual until the ledger reads it."""
import numpy as np
import pytest
import torch
import warp as wp

from scripts.gpu.one_hop_world_v365 import make_one_hop_world_v365
from scripts.gpu.one_hop_energy_ledger_v386 import decompose_step_energy_v386
from baselines_clean.unified_e2e_train_eval_2xt4 import compute_v395_step_kpis
from zhang_xue.gpu.kernels.radio_energy_v383 import (
    commit_actual_radio_v383, debit_actual_radio_v383,
)


@pytest.mark.parametrize("compatibility", [False, True])
def test_muted_funded_radio_preserves_compensation_until_retirement(compatibility):
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    b, n = w.buffers, w.network
    b['battery'].fill_(64.0)
    # A representable residual smaller than half an ULP of this balance.
    residual = -(2.0 ** -19)
    b['battery_comp'].fill_(residual)
    n.data['radio_alive'].zero_()
    b['step_blocked'].zero_()
    n.data['overflow'].zero_()
    args = [n.state, n.dims, b['battery'], b['battery_comp'],
            b['step_blocked'], b['step_radio_energy_j']]
    if compatibility:
        wp.launch(debit_actual_radio_v383, (1, 6),
                  inputs=args + [1.0, 1.0, 0.2, 0.25], device='cpu')
    else:
        scratch = wp.zeros((1, 6), dtype=wp.float32, device='cpu')
        wp.launch(commit_actual_radio_v383, (1, 6),
                  inputs=args + [scratch, scratch], device='cpu')
    np.testing.assert_array_equal(b['battery_comp'].numpy(), residual)
    np.testing.assert_array_equal(b['battery'].numpy(), 64.0)
    np.testing.assert_array_equal(b['step_radio_energy_j'].numpy(), 0.0)


def test_retirement_ledger_keeps_compensation_delta_when_post_balance_is_zero():
    w = make_one_hop_world_v365(envs=1, hello_frame_bytes=82, neighbor82_v377=True)
    b, n = w.buffers, w.network.data
    for k in ('tx_airtime', 'hello_tx_airtime_us', 'data_tx_airtime_us',
              'hello_extra_energy_j', 'data_extra_energy_j',
              'ack_extra_energy_j_v392', 'radio_listen_energy_j'):
        n[k].zero_()
    b['battery'].zero_()
    b['battery_comp'].zero_()
    b['step_radio_energy_j'].zero_()
    b['step_retired_writeoff_j'].fill_(64.0)
    before = torch.full((1, 6), 64.0)
    comp = torch.full((1, 6), -(2.0 ** -19))
    ledger = decompose_step_energy_v386(w, before, None, battery_comp_pre=comp)
    assert ledger['rounding_j'] == pytest.approx(float(comp.sum()), abs=1e-12)


def test_step_kpis_include_kahan_delta_on_retirement():
    # Exactly representable numbers isolate the algebra from FP32 rounding.
    out = compute_v395_step_kpis(
        pre_battery=torch.tensor([[64.0]]), post_battery=torch.tensor([[0.0]]),
        pre_battery_comp=torch.tensor([[-0.125]]),
        post_battery_comp=torch.tensor([[0.0]]),
        retirement_writeoff=torch.tensor([[64.125]]),
        violations=torch.zeros((1, 3), dtype=torch.int32),
        alive_after=torch.zeros((1, 1), dtype=torch.bool),
    )
    assert out['energy_j'].item() == 0.0
    assert out['battery_delta_j'].item() == 64.125
