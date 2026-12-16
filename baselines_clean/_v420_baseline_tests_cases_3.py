"""Retained test bodies extracted without changing their assertions."""
from baselines_clean._v420_baseline_tests_support import *

def test_4_canonical_masac() -> None:
    N, obs_dim, cont_dim = 6, 24, 4

    for share_param in (True, False):
        for disc_dim in (0, 8):
            tag = f"MASAC(share={share_param},disc={disc_dim})"
            torch.manual_seed(42)
            agent = CanonicalMASACFP32(
                MASACConfig(
                    num_agents=N,
                    obs_dim=obs_dim,
                    cont_dim=cont_dim,
                    disc_dim=disc_dim,
                    hidden_dims=(64, 64),
                    share_param=share_param,
                ),
                device=DEVICE,
            )

            # 4a. act() stochastic & deterministic
            batch = _make_synthetic_batch(bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim)
            ac_st1, ad_st1 = agent.act(batch["obs"], explore=True)
            ac_st2, _ = agent.act(batch["obs"], explore=True)
            ac_det1, ad_det1 = agent.act(batch["obs"], explore=False)
            ac_det2, ad_det2 = agent.act(batch["obs"], explore=False)

            assert ac_st1.dtype == torch.float32 and ac_det1.dtype == torch.float32
            assert torch.isfinite(ac_st1).all() and torch.isfinite(ac_det1).all()
            assert not torch.equal(ac_st1, ac_st2), f"{tag}: stochastic act() identical across two calls"
            assert torch.equal(ac_det1, ac_det2), f"{tag}: deterministic act() not deterministic"
            if disc_dim > 0:
                assert ad_det1 is not None and ad_det2 is not None
                assert torch.equal(ad_det1, ad_det2)
                vd = agent.adapter.get_valid_disc_mask(batch["obs"], batch["obs"][..., 9] > 0.5)
                assert vd.gather(-1, ad_det1.long().unsqueeze(-1)).squeeze(-1).all()
            else:
                assert ad_st1 is None and ad_det1 is None

            # 4b. LOG_STD bounds under extreme inputs
            extreme_obs = torch.randn((8, N, obs_dim), dtype=torch.float32) * 1000.0
            _, log_std_ext, _ = agent.actor(extreme_obs)
            assert (log_std_ext >= LOG_STD_MIN - 1e-6).all() and (log_std_ext <= LOG_STD_MAX + 1e-6).all(), (
                f"{tag}: log_std out of [{LOG_STD_MIN}, {LOG_STD_MAX}]: "
                f"[{log_std_ext.min().item()}, {log_std_ext.max().item()}]"
            )

            # 4c. 10 update() steps: zero NaN/Inf, strict FP32
            for step_i in range(10):
                b = _make_synthetic_batch(
                    bsz=32, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, seed=200 + step_i
                )
                metrics = agent.update(b)
                _assert_all_floats_fp32(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_dict(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_module(agent, f"{tag}.step[{step_i}]")
                assert all(p.requires_grad for p in agent.critic.parameters())

            # 4d. BranchlessMaskedAdamFP32 exact ZERO drift on log_alpha_d when valid_count == 1
            if disc_dim > 0:
                assert agent.log_alpha_d is not None and agent.alpha_d_opt is not None
                # Confirm momentum & step_count are already warmed up (> 0) from the 10 updates above!
                assert (agent.alpha_d_opt.step_count > 0).all(), f"{tag}: expected warm alpha_d_opt.step_count > 0"
                assert agent.alpha_d_opt.m.abs().sum().item() > 0.0, f"{tag}: expected non-zero momentum m"

                log_ad_before = agent.log_alpha_d.clone()
                m_before = agent.alpha_d_opt.m.clone()
                v_before = agent.alpha_d_opt.v.clone()
                step_before = agent.alpha_d_opt.step_count.clone()

                # Construct 5 batches where EVERY state has ONLY 1 valid discrete option (SILENT=0)
                single_opt_mask = torch.zeros((32, N, disc_dim), dtype=torch.bool)
                single_opt_mask[..., 0] = True
                for s_i in range(5):
                    b_single = _make_synthetic_batch(
                        bsz=32,
                        num_agents=N,
                        obs_dim=obs_dim,
                        cont_dim=cont_dim,
                        disc_dim=disc_dim,
                        seed=500 + s_i,
                        valid_disc_mask=single_opt_mask,
                    )
                    agent.update(b_single)

                assert torch.equal(agent.log_alpha_d, log_ad_before), (
                    f"{tag}: log_alpha_d drifted on valid_count==1! "
                    f"delta={(agent.log_alpha_d - log_ad_before).abs().max().item()}"
                )
                assert torch.equal(agent.alpha_d_opt.m, m_before), f"{tag}: alpha_d_opt.m drifted on valid_count==1!"
                assert torch.equal(agent.alpha_d_opt.v, v_before), f"{tag}: alpha_d_opt.v drifted on valid_count==1!"
                assert torch.equal(agent.alpha_d_opt.step_count, step_before), (
                    f"{tag}: alpha_d_opt.step_count advanced on valid_count==1!"
                )

            # 4e. Alive-masking in act() & zero dead-agent actor grad
            dead_alive = torch.ones((16, N), dtype=torch.bool)
            dead_alive[:, 1] = False
            dead_alive[:, 4] = False
            b_dead = _make_synthetic_batch(
                bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=dead_alive
            )
            for exp_flag in (True, False):
                ac, ad = agent.act(b_dead["obs"], explore=exp_flag)
                for dead_idx in (1, 4):
                    assert torch.equal(ac[:, dead_idx, :2], torch.zeros_like(ac[:, dead_idx, :2]))
                    assert torch.equal(ac[:, dead_idx, 2:], torch.full_like(ac[:, dead_idx, 2:], -1.0))
                    if disc_dim > 0:
                        assert ad is not None and (ad[:, dead_idx] == 0).all()

            if not share_param:
                captured_grads: List[torch.Tensor] = []
                hooks = [
                    p.register_hook(lambda g, cg=captured_grads: cg.append(g.detach().clone()))
                    for p in agent.actor.parameters()
                ]
                try:
                    agent.update(b_dead)
                finally:
                    for h in hooks:
                        h.remove()
                for g in captured_grads:
                    for dead_idx in (1, 4):
                        assert torch.equal(g[dead_idx], torch.zeros_like(g[dead_idx])), (
                            f"{tag}: dead agent {dead_idx} received non-zero actor grad"
                        )
            else:
                all_dead = torch.zeros((16, N), dtype=torch.bool)
                b_all_dead = _make_synthetic_batch(
                    bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=all_dead
                )
                captured_grads_sh: List[torch.Tensor] = []
                hooks = [
                    p.register_hook(lambda g, cg=captured_grads_sh: cg.append(g.detach().clone()))
                    for p in agent.actor.parameters()
                ]
                try:
                    agent.update(b_all_dead)
                finally:
                    for h in hooks:
                        h.remove()
                for g in captured_grads_sh:
                    assert torch.equal(g, torch.zeros_like(g)), f"{tag}: all-dead batch produced non-zero grad"

            # 4f. save() / load() exact state restoration
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = Path(tmpdir) / "masac.pt"
                agent.save(ckpt_path)
                ref_c, ref_d = agent.act(batch["obs"], explore=False)

                agent2 = CanonicalMASACFP32(agent.cfg, device=DEVICE)
                agent2.load(ckpt_path, load_optimizers=True)
                assert agent2.update_steps == agent.update_steps
                for k, v in agent.state_dict().items():
                    assert torch.equal(v, agent2.state_dict()[k]), f"{tag}: state_dict mismatch on {k}"
                got_c, got_d = agent2.act(batch["obs"], explore=False)
                assert torch.equal(ref_c, got_c)
                if disc_dim > 0:
                    assert ref_d is not None and got_d is not None and torch.equal(ref_d, got_d)

    print(
        "  [OK] CanonicalMASACFP32 passed all 4 modes "
        "(act, LOG_STD bounds, 10 updates, exact zero log_alpha_d drift on valid_count==1, alive-mask, save/load)."
    )


def test_5_end_to_end_harness_smoke() -> None:
    # 5a. Ensure fast_train_eval_2xt4 loads canonical classes (NOT silent fallbacks!)
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    import fast_train_eval_2xt4 as fte

    r_buf = fte.build_replay_buffer(8, 6, 6, 90, 4, 8, DEVICE)
    a_matd3 = fte.build_agent("matd3", True, 6, 90, 4, 8, DEVICE, 44)
    a_masac = fte.build_agent("masac", True, 6, 90, 4, 8, DEVICE, 44)
    assert type(r_buf).__name__ == "GpuRingReplayFP32", f"Got fallback replay: {type(r_buf).__name__}"
    assert type(a_matd3).__name__ == "CanonicalMATD3FP32", f"Got fallback MATD3: {type(a_matd3).__name__}"
    assert type(a_masac).__name__ == "CanonicalMASACFP32", f"Got fallback MASAC: {type(a_masac).__name__}"

    # 5b. Execute CLI --self-test for both MATD3 and MASAC on CPU
    script = str(_THIS_DIR / "fast_train_eval_2xt4.py")
    for algo in ("matd3", "masac"):
        cmd = [sys.executable, script, "--self-test", "--algo", algo]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, (
            f"--self-test --algo {algo} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        # Parse trailing JSON RunSummary from stdout
        json_start = proc.stdout.rfind("\n{\n")
        assert json_start != -1, f"No JSON RunSummary found in stdout for {algo}:\n{proc.stdout}"
        summary = json.loads(proc.stdout[json_start:])
        assert summary["algo"] == algo
        assert summary["total_updates"] > 0, f"Expected updates > 0, got {summary}"
        assert summary["last_eval"] is not None, f"Expected eval metrics, got {summary}"
        for k, v in summary["last_eval"].items():
            assert math.isfinite(float(v)), f"Non-finite eval metric {k}={v}"
        print(
            f"  [OK] fast_train_eval_2xt4.py --self-test --algo {algo}: "
            f"updates={summary['total_updates']}, env_sps={summary['env_sps']:.1f}, "
            f"eval_ret={summary['last_eval']['eval_return_mean']:.3f}"
        )

__all__ = ['test_4_canonical_masac', 'test_5_end_to_end_harness_smoke']
