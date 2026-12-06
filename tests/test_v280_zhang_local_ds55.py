"""V280: actor must use unpooled private-cell F/U, not 10x10 spatial tensors."""
import numpy as np
import pytest
import torch
from zhang_xue.learners.actor_adapter import (
    actor_observation_dim_v277, encode_actor_observation_v277,
)


def _inputs():
    raw = torch.arange(2*6*549, dtype=torch.float32).reshape(2, 6, 549) / 10000
    raw[..., 4] = 1.
    mask = torch.zeros(2, 6, 3)
    mask[..., 0] = 1
    local = torch.zeros(2, 6, 2)
    local[..., 0] = 0.35
    local[..., 1] = 0.45
    return raw, mask, local


def test_zhang55_dimension_and_slot_provenance():
    raw, mask, local = _inputs()
    got = encode_actor_observation_v277(raw, mask, "zhang_local55", local_ds=local)
    full = encode_actor_observation_v277(raw, mask, "full553")
    assert got.shape == (2, 6, 55)
    assert actor_observation_dim_v277(549, "zhang_local55", 3) == 55
    assert torch.equal(got[..., :14], full[..., :14])
    assert torch.equal(got[..., 14:16], local)
    assert torch.equal(got[..., 16:], full[..., 514:])
    assert torch.equal(got[..., -3:], mask)
    # 14 telemetry + 2 precise DS values + 35 HELLO + 1 GCS dist + 3 masks
    assert 14 + 2 + 35 + 1 + 3 == 55


def test_local_mass_values_must_not_be_replaced_by_spatial_pooling():
    raw, mask, local = _inputs()
    raw[...,14:314] = 0.8  # pooled maps have unrelated values
    got = encode_actor_observation_v277(raw, mask, "zhang_local55", local_ds=local)
    assert torch.allclose(got[...,14], torch.full_like(got[...,14], 0.35))
    assert torch.allclose(got[...,15], torch.full_like(got[...,15], 0.45))


def test_fail_closed_missing_and_invalid_local_evidence():
    raw, mask, local = _inputs()
    with pytest.raises((TypeError, ValueError)):
        encode_actor_observation_v277(raw,mask,"zhang_local55")
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw,mask,"zhang_local55",local_ds=local[...,:1])
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw,mask,"zhang_local55",local_ds=local*3.0)
    with pytest.raises(ValueError):
        encode_actor_observation_v277(raw[...,:514],mask,"zhang_local55",local_ds=local)
    with pytest.raises(ValueError):
        actor_observation_dim_v277(514,"zhang_local55",3)


def test_torch_numpy_parity():
    raw, mask, local = _inputs()
    got = encode_actor_observation_v277(raw, mask, "zhang_local55",local_ds=local).numpy()
    other = encode_actor_observation_v277(raw.numpy(),mask.numpy(),"zhang_local55",local_ds=local.numpy())
    np.testing.assert_array_equal(got,other)


def test_native_cell_is_receiver_private_and_not_pooled():
    """Inject evidence into one native cell and reject 2x2 pooling/GCS oracle."""
    import warp as wp
    from zhang_xue.gpu.mission_v80 import GPUWorldV80Params, WarpParallelMissionV80
    from zhang_xue.gpu.zhang_local_ds_v280 import local_ds_from_world_v280
    from zhang_xue.belief.dempster_shafer import fuse_raw_provenance_counts
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    scenario = root / "research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml"
    p = GPUWorldV80Params.from_yaml(scenario, envs=1, device="cpu", seed=44)
    w = WarpParallelMissionV80(p)
    current = local_ds_from_world_v280(w, learner_device="cpu")
    assert current.shape == (1, 6, 2)
    assert current[0, 0].tolist() == pytest.approx([0., 1.])

    pos = wp.to_torch(w.buffers["positions"])
    xx, yy = (int(pos[0, 0, 0] // 50), int(pos[0, 0, 1] // 50))
    cid = yy*20+xx
    # A distinct cell in the same 2x2 pooled block.
    nx = (xx ^ 1)
    neighbor = yy*20+nx
    assert cid != neighbor and cid//40 == neighbor//40
    ledger_pos = wp.to_torch(w.network.state.ledger_pos)
    ledger_neg = wp.to_torch(w.network.state.ledger_neg)
    ledger_gen = wp.to_torch(w.network.state.ledger_gen)
    ledger_pos[0,0,0,neighbor] = 3
    ledger_gen[0,0,0,neighbor] = 0
    # If values were read from pooled 10x10 maps, a neighbor's evidence
    # would contaminate current feature; the local-cell feature must not.
    got = local_ds_from_world_v280(w, learner_device="cpu")
    assert got[0,0].tolist() == pytest.approx([0.,1.])
    # GCS evidence cannot leak into UAV's private observation.
    ledger_pos[0,6,0,cid] = 6
    ledger_gen[0,6,0,cid] = 0
    got = local_ds_from_world_v280(w, learner_device="cpu")
    assert got[0,0].tolist() == pytest.approx([0.,1.])
    # The current UAV's own evidence must change F and U.
    ledger_pos[0,0,0,cid] = 2
    ledger_neg[0,0,0,cid] = 1
    ledger_gen[0,0,0,cid] = 0
    got = local_ds_from_world_v280(w, learner_device="cpu")
    assert got[0,0,0] > 0.1 and got[0,0,1] < 0.2
    # Must match CPU reference DS fusion (same counts and sensor masses).
    positive = ledger_pos[0,0,:,cid].numpy()
    negative = ledger_neg[0,0,:,cid].numpy()
    gen = ledger_gen[0,0,:,cid].numpy()
    reference = fuse_raw_provenance_counts(
        positive, negative, gen, mf=p.ds_mf, me=p.ds_me, mode="sum"
    )
    assert got[0,0].tolist() == pytest.approx([reference[0],reference[2]],abs=2e-5)


@pytest.mark.parametrize("algorithm", ["matd3", "masac"])
def test_v280_real_training_and_heldout_on_cpu(algorithm, tmp_path):
    """Run the entrypoint, not just a dimension helper, through actual updates."""
    from pathlib import Path
    import subprocess
    import sys
    import os
    import json

    root = Path(__file__).resolve().parents[1]
    launcher = root / "scripts/gpu/run_v280_zhang_local_ds55.py"
    out = tmp_path / (algorithm+"_local55.json")
    cmd = [
        sys.executable,str(launcher),
        "--algorithm",algorithm,
        "--allow-experimental-physics",
        "--world-device","cpu","--learner-device","cpu",
        "--envs","2","--steps","3","--horizon","5",
        "--batch-size","2","--learning-starts","2",
        "--replay-capacity","16","--updates-per-step","1",
        "--eval-episodes","1","--eval-seed","55",
        "--output",str(out),
    ]
    env=os.environ.copy()
    env["PYTHONPATH"]=".:src:research/zhang_xue/src"
    proc=subprocess.run(cmd,cwd=root,env=env,capture_output=True,text=True,timeout=90)
    assert proc.returncode==0,proc.stderr[-1400:]
    data=json.loads(out.read_text())
    assert data["actor_observation_dim"]==55
    assert data["actor_observation_mode"]=="zhang_local55"
    assert data["learning_updates_executed"]
    assert data["integration_pass"] and data["safety_gate_pass"]
    assert data["heldout_evaluation"]["eval_episodes_requested"]==1


def test_v280_entrypoint_selection_and_frozen_contract():
    import importlib.util
    from pathlib import Path
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts/gpu/run_v280_zhang_local_ds55.py"
    spec = importlib.util.spec_from_file_location("v280_zhang", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cmd = module.build_command(["--algorithm","matd3","--output","example.json"])
    assert cmd[0] == sys.executable
    assert cmd[cmd.index("--actor-observation-mode")+1]=="zhang_local55"
    assert cmd[cmd.index("--baseline-mode")+1]=="canonical_continuous"
    assert cmd[cmd.index("--replay-action-mode")+1]=="raw"
    assert "--allow-experimental-physics" not in cmd
    for override in ("--actor-observation-mode","--scenario","--scenario-set",
                     "--learner-config","--baseline-mode","--replay-action-mode","--resume"):
        with pytest.raises(ValueError):
            module.build_command([override,"full553"])
