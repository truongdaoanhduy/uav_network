"""V162: init stream regression and source-based IEEE 802.11b airtime units.

Upstream pinned at c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
No network access or upstream source required to execute the tests.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def test_heldout_warp_initialization_borrows_active_torch_cuda_stream():
    """V161 only wrapped world.step, not constructor creating Warp device state."""
    p=ROOT/"scripts/gpu/episode_metrics_v87.py"
    src=p.read_text()
    fn=next(n for n in ast.parse(src).body
            if isinstance(n,ast.FunctionDef) and n.name=="evaluate_policy_heldout")
    init_calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and
                isinstance(n.func,ast.Name) and n.func.id=="WarpParallelMissionV80"]
    assert len(init_calls)>=1, "Expected Warp world constructor in held-out evaluator"
    scoped=[n for n in ast.walk(fn) if isinstance(n,ast.With) and any(
        isinstance(i.context_expr,ast.Call) and
        isinstance(i.context_expr.func,ast.Attribute) and
        isinstance(i.context_expr.func.value,ast.Name) and
        i.context_expr.func.value.id=="wp" and i.context_expr.func.attr=="ScopedStream"
        for i in n.items)]
    # Conditional RHS constructs either World. Both constructor calls, not
    # just a direct Assign(Call), must be inside the stream context.
    constructor_names={"WarpParallelMissionV80","WarpParallelMissionV288"}
    assert any(constructor_names <= {
        call.func.id for statement in w.body if isinstance(statement,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="world" for t in statement.targets)
        for call in ast.walk(statement.value) if isinstance(call,ast.Call)
        and isinstance(call.func,ast.Name)
    } for w in scoped), "Both CUDA World constructors must live inside ScopedStream"


def test_upstream_ieee80211b_1024_byte_data_airtime_is_4328_microseconds():
    """UavNetSim utils/config.py defines lengths in BITS; bit rate is bits/s."""
    payload_bits=1024*8
    ip_header_bits=20*8
    mac_header_bits=14*8
    phy_header_bits=(128+16)+(8+8+16+16)
    bit_rate=2e6
    us=(payload_bits+ip_header_bits+mac_header_bits+phy_header_bits)/bit_rate*1e6
    assert us==4328.0
    assert math.isclose(us/1000,4.328,rel_tol=0,abs_tol=1e-12)
    # Guard against the erroneous "4.328 microseconds" statement in V162 report.
    assert us!=4.328


def test_upstream_noise_formula_matches_locked_v157_constant():
    import yaml
    derived_noise=1e-3 * 10**((-174+10*math.log10(22e6)+7)/10)
    cfg=yaml.safe_load((ROOT/"research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml").read_text())
    assert math.isclose(cfg["mac_noise_power_w"],derived_noise,rel_tol=1e-12)
