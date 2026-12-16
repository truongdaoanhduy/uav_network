"""Retained test bodies extracted without changing their assertions."""
from baselines_clean._v420_unified_tests_support import *

@pytest.mark.parametrize("algo", ["matd3", "masac"])
def test_unified_runner_self_test_canonical_algos(algo: str) -> None:
    """unified_e2e_train_eval_2xt4.py --self-test passes for MATD3 and MASAC and populates terminal eval metrics."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            str(UNIFIED_RUNNER),
            "--self-test",
            "--algo",
            algo,
            "--device",
            "cpu",
            "--checkpoint-dir",
            tmp,
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"--self-test failed for {algo}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        summary = _parse_trailing_json(proc.stdout)
        assert summary["algo"] == algo
        assert summary["total_updates"] > 0
        last_eval = summary["last_eval"]
        assert last_eval is not None
        for key in (
            "eval_matured_pdr_pct",
            "eval_aoi_mean",
            "eval_coverage_mean",
            "eval_energy_mean",
            "eval_collision_rate",
            "eval_return_mean",
        ):
            assert key in last_eval, f"Missing terminal eval key {key} for {algo}"
            assert math.isfinite(last_eval[key]), f"Non-finite {key}={last_eval[key]} for {algo}"


@pytest.mark.parametrize("algo", ["matd3", "masac"])
def test_unified_runner_exact_checkpoint_save_and_resume(algo: str) -> None:
    """T3-LIMIT-06: 6 steps uninterrupted vs 3 steps -> save -> --resume-from -> 3 steps; exact weight equality."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dir_unint = tmp_path / f"unint_{algo}"
        dir_split1 = tmp_path / f"split1_{algo}"
        dir_split2 = tmp_path / f"split2_{algo}"

        common = [
            sys.executable,
            str(UNIFIED_RUNNER),
            "--algo",
            algo,
            "--self-test",
            "--mode",
            "single_gpu",
            "--device",
            "cpu",
            "--seed",
            "7",
            "--num-envs",
            "8",
            "--eval-envs",
            "4",
            "--replay-steps-per-env",
            "32",
            "--boundary-capacity",
            "32",
            "--batch-size",
            "16",
            "--utd",
            "2",
            "--warmup-outer-steps",
            "2",
            "--horizon",
            "12",
            "--eval-interval",
            "100",
            "--log-interval",
            "100",
            "--save-full-checkpoint",
        ]

        tag = f"{algo}_seed7_E8_T32_cpu"

        # Run A: 6 uninterrupted outer steps
        r_a = subprocess.run(
            common + ["--outer-steps", "6", "--checkpoint-dir", str(dir_unint)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_a.returncode == 0, f"Uninterrupted run failed ({algo}):\n{r_a.stdout}\n{r_a.stderr}"

        # Run B1: 3 outer steps + save full checkpoint
        r_b1 = subprocess.run(
            common + ["--outer-steps", "3", "--checkpoint-dir", str(dir_split1)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_b1.returncode == 0, f"Split-1 run failed ({algo}):\n{r_b1.stdout}\n{r_b1.stderr}"
        ckpt_step3 = dir_split1 / f"{tag}_full_session.pt"
        assert ckpt_step3.exists(), f"Missing step-3 checkpoint: {ckpt_step3}"

        # Run B2: resume from step 3 -> run to step 6
        r_b2 = subprocess.run(
            common
            + [
                "--outer-steps",
                "6",
                "--resume-from",
                str(ckpt_step3),
                "--checkpoint-dir",
                str(dir_split2),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_b2.returncode == 0, f"Split-2 resume run failed ({algo}):\n{r_b2.stdout}\n{r_b2.stderr}"

        ckpt_unint = torch.load(
            str(dir_unint / f"{tag}_full_session.pt"), map_location="cpu", weights_only=False
        )
        ckpt_resumed = torch.load(
            str(dir_split2 / f"{tag}_full_session.pt"), map_location="cpu", weights_only=False
        )

        assert ckpt_unint["step"] == ckpt_resumed["step"] == 6
        assert ckpt_unint["total_updates"] == ckpt_resumed["total_updates"]
        assert ckpt_unint["total_updates"] > 0

        sd_a = ckpt_unint["agent_state"]["model_state_dict"]
        sd_b = ckpt_resumed["agent_state"]["model_state_dict"]
        assert set(sd_a.keys()) == set(sd_b.keys())
        for k in sorted(sd_a.keys()):
            assert torch.equal(sd_a[k], sd_b[k]), (
                f"Resume mismatch on {algo} tensor '{k}': "
                f"max_abs_diff={(sd_a[k].float() - sd_b[k].float()).abs().max().item():.3e}"
            )


def test_real_terminal_matured_pdr_eval_keys_and_bounds() -> None:
    """T3-LIMIT-04: evaluate_vectorized populates terminal matured-PDR, AoI, coverage, energy, collision cleanly."""
    torch.manual_seed(11)
    env = SyntheticNeighbor82Env(
        num_envs=16,
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        horizon=20,
        device="cpu",
    )
    agent = CanonicalMASACFP32(
        num_agents=6, obs_dim=90, cont_dim=4, disc_dim=8,
        hidden_dims=(32, 32), device="cpu",
    )
    res = evaluate_vectorized(agent, env, horizon=20, seed=10_000, eval_tail_silent_steps=6)

    required_keys = (
        "eval_matured_pdr_pct",
        "eval_aoi_mean",
        "eval_coverage_mean",
        "eval_energy_mean",
        "eval_collision_rate",
        "eval_gcs_offered",
        "eval_gcs_received",
        "eval_return_mean",
        "eval_ep_len_mean",
    )
    for k in required_keys:
        assert k in res, f"Missing eval key {k}"
        assert math.isfinite(res[k]), f"Non-finite eval key {k}={res[k]}"

    assert 0.0 <= res["eval_matured_pdr_pct"] <= 100.0
    assert 0.0 <= res["eval_coverage_mean"] <= 1.0
    assert 0.0 <= res["eval_collision_rate"] <= 1.0
    assert res["eval_energy_mean"] >= 0.0
    assert res["eval_aoi_mean"] >= 0.0


def test_eval_vectorized_zero_sync_and_nonzero_matured_pdr() -> None:
    """T3-LIMIT-04: evaluate_vectorized has 0 .item() syncs in loop and reports >0 matured PDR when GCS TX occurs."""
    class _AlwaysGcsTxAgent:
        def act(self, obs: torch.Tensor, *, explore: bool = False):
            e, n, _ = obs.shape
            cont = torch.zeros((e, n, 4), dtype=torch.float32, device=obs.device)
            disc = torch.full((e, n), 7, dtype=torch.uint8, device=obs.device)  # route 7 = GCS TX
            return cont, disc

    orig_item = torch.Tensor.item
    item_calls = []

    def _track_item(self, *a, **kw):
        item_calls.append(1)
        return orig_item(self, *a, **kw)

    env = SyntheticNeighbor82Env(
        num_envs=16, num_agents=6, obs_dim=90, cont_dim=4, disc_dim=8, horizon=24, device="cpu"
    )
    torch.Tensor.item = _track_item
    try:
        res = evaluate_vectorized(_AlwaysGcsTxAgent(), env, horizon=24, seed=10_000, eval_tail_silent_steps=6)
    finally:
        torch.Tensor.item = orig_item

    assert len(item_calls) == 0, f"evaluate_vectorized called .item() {len(item_calls)} times"
    assert res["eval_gcs_offered"] > 0.0
    assert res["eval_gcs_received"] > 0.0
    assert 0.0 < res["eval_matured_pdr_pct"] <= 100.0

__all__ = ['test_unified_runner_self_test_canonical_algos', 'test_unified_runner_exact_checkpoint_save_and_resume', 'test_real_terminal_matured_pdr_eval_keys_and_bounds', 'test_eval_vectorized_zero_sync_and_nonzero_matured_pdr']
