"""Evaluation reuse is bound to both the bank and the evaluating implementation."""
import json
import pytest
from scripts.presets.selected_v424 import main


def test_completed_evaluation_rejects_changed_evaluator_identity(tmp_path, monkeypatch):
    import scripts.eval_pool4000.coordinator as coordinator
    from scripts.eval_pool4000 import pipeline_v424 as pipeline
    train, output = tmp_path/"train", tmp_path/"eval"
    main(["train", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
          "--outer-steps", "8", "--checkpoint-dir", str(train)])
    cmd = ["evaluate", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
           "--bank-dir", str(train/"actor_bank"), "--output-dir", str(output)]
    main(cmd)
    receipt = json.loads((output/"complete_v424.json").read_text())
    expected = coordinator.evaluation_source_digest()
    assert receipt.get("evaluation_source_digest") == expected
    heldout = json.loads((output/"heldout_test.json").read_text())
    assert heldout.get("evaluation_source_digest") == expected
    before = (output/"heldout_test.json").read_bytes()
    # Simulate a source-tree byte change without editing the live repository.
    monkeypatch.setattr(coordinator, "evaluation_source_digest", lambda: "f"*64)
    with pytest.raises(ValueError, match="different|source|evaluation"):
        main(cmd)
    assert (output/"heldout_test.json").read_bytes() == before


@pytest.mark.parametrize("change", ["source", "params"])
def test_evaluation_rejects_changed_world_implementation_or_parameters(tmp_path, monkeypatch, change):
    import scripts.gpu.one_hop_checkpoint_v383 as world_checkpoint
    train, output = tmp_path/"train", tmp_path/"eval"
    main(["train", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
          "--outer-steps", "8", "--checkpoint-dir", str(train)])
    path = train/"actor_bank/architecture_v424.json"
    arch = json.loads(path.read_text())
    assert arch["world_contract"]["params"]["e_max_j"] == 220000.
    assert "envs" not in arch["world_contract"]["params"]
    assert "seed" not in arch["world_contract"]["params"]
    if change == "source":
        monkeypatch.setattr(world_checkpoint, "source_digest", lambda: "e"*64)
    else:
        arch["world_contract"]["params"]["e_max_j"] = 300000.
        path.write_text(json.dumps(arch))
    with pytest.raises(ValueError, match="physics|world"):
        main(["evaluate", "--algo", "matd3", "--profile", "smoke", "--device", "cpu",
              "--bank-dir", str(train/"actor_bank"), "--output-dir", str(output)])
    assert not (output/"complete_v424.json").exists()
