"""Behavioral contracts for enabling MATD3 regularization in the real runner."""
import pytest
import torch
from baselines_clean import unified_e2e_train_eval_2xt4 as runner


def build(weight, algo="matd3"):
    return runner.build_agent(algo, True, 2, 24, 4, 8,
                              torch.device("cpu"), 44,
                              matd3_pre_tanh_l2=weight)


def test_cli_coefficient_reaches_the_actual_learner():
    args = runner.build_parser().parse_args(
        ["--algo", "matd3", "--matd3-pre-tanh-l2", "0.1"])
    learner = build(args.matd3_pre_tanh_l2)
    assert learner.cfg.pre_tanh_l2_weight == 0.1


def test_default_preserves_unregularized_baseline():
    args = runner.build_parser().parse_args(["--algo", "matd3"])
    assert build(args.matd3_pre_tanh_l2).cfg.pre_tanh_l2_weight == 0.0


def test_resume_rejects_a_changed_regularization_objective_before_loading_state(tmp_path):
    args = runner.build_parser().parse_args(["--algo", "matd3", "--device", "cpu"])
    args.matd3_pre_tanh_l2 = 0.0
    checkpoint = {"schema": runner.FULL_CKPT_SCHEMA, "algo": "matd3",
                  "experiment_contract": runner._checkpoint_config(args, args.seed),
                  "baseline_source_sha256": runner._baseline_source_digest()}
    path = tmp_path / "session.pt"
    torch.save(checkpoint, path)
    args.matd3_pre_tanh_l2 = 0.1
    with pytest.raises(ValueError, match="experiment contract mismatch"):
        runner.load_full_checkpoint(path, args=args, agent=None, replay=None,
                                    env=None, device=torch.device("cpu"))


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_invalid_regularization_is_rejected_before_world_allocation(value, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--algo", "matd3", "--matd3-pre-tanh-l2", value])
    assert exc.value.code == 2
    assert "finite and nonnegative" in capsys.readouterr().err


def test_other_algorithms_cannot_silently_ignore_regularization():
    with pytest.raises(ValueError, match="only.*matd3"):
        build(0.1, "masac")
