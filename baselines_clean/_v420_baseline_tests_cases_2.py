"""Retained test bodies extracted without changing their assertions."""
from baselines_clean._v420_baseline_tests_support import *

def test_3_canonical_matd3() -> None:
    N, obs_dim, cont_dim = 6, 24, 4

    for share_param in (True, False):
        for disc_dim in (0, 8):
            tag = f"MATD3(share={share_param},disc={disc_dim})"
            torch.manual_seed(42)
            agent = CanonicalMATD3FP32(
                MATD3Config(
                    num_agents=N,
                    obs_dim=obs_dim,
                    cont_dim=cont_dim,
                    disc_dim=disc_dim,
                    hidden_dims=(64, 64),
                    share_param=share_param,
                    policy_delay=2,
                ),
                device=DEVICE,
            )

            # 3a. act() explore & eval
            batch = _make_synthetic_batch(bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim)
            act_c_exp, act_d_exp = agent.act(batch["obs"], explore=True)
            act_c_ev1, act_d_ev1 = agent.act(batch["obs"], explore=False)
            act_c_ev2, act_d_ev2 = agent.act(batch["obs"], explore=False)

            assert act_c_exp.dtype == torch.float32 and act_c_ev1.dtype == torch.float32
            assert torch.isfinite(act_c_exp).all() and torch.isfinite(act_c_ev1).all()
            assert torch.equal(act_c_ev1, act_c_ev2), f"{tag}: eval act() not deterministic"
            # XY disk projection check
            xy_norm = torch.linalg.vector_norm(act_c_ev1[..., :2], dim=-1)
            assert (xy_norm <= 1.0 + 1e-5).all(), f"{tag}: XY norm exceeded 1.0: {xy_norm.max()}"
            if disc_dim > 0:
                assert act_d_exp is not None and act_d_ev1 is not None and act_d_ev2 is not None
                assert act_d_exp.dtype == torch.uint8 and act_d_ev1.dtype == torch.uint8
                assert torch.equal(act_d_ev1, act_d_ev2), f"{tag}: eval disc act not deterministic"
                vd = agent.adapter.get_valid_disc_mask(batch["obs"], batch["obs"][..., 9] > 0.5)
                chosen_ok = vd.gather(-1, act_d_ev1.long().unsqueeze(-1)).squeeze(-1)
                assert chosen_ok.all(), f"{tag}: chose invalid discrete action!"
            else:
                assert act_d_exp is None and act_d_ev1 is None

            # 3b. 10 update() steps: zero NaN/Inf, strict FP32, critic grads restored
            for step_i in range(10):
                b = _make_synthetic_batch(
                    bsz=32, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, seed=100 + step_i
                )
                metrics = agent.update(b)
                _assert_all_floats_fp32(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_dict(metrics, f"{tag}.metrics[{step_i}]")
                _assert_finite_module(agent, f"{tag}.step[{step_i}]")
                assert all(p.requires_grad for p in agent.critic.parameters()), (
                    f"{tag}: critic.requires_grad not restored!"
                )

            # 3c. Alive-masking in act() AND zero actor gradient for dead UAVs
            dead_alive = torch.ones((16, N), dtype=torch.bool)
            dead_alive[:, 2] = False  # UAV 2 dead in all samples
            dead_alive[:, 5] = False  # UAV 5 dead in all samples
            b_dead = _make_synthetic_batch(
                bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=dead_alive
            )
            for exp_flag in (True, False):
                ac, ad = agent.act(b_dead["obs"], explore=exp_flag)
                for dead_idx in (2, 5):
                    assert torch.equal(ac[:, dead_idx, :2], torch.zeros_like(ac[:, dead_idx, :2])), (
                        f"{tag}: dead UAV flight != 0"
                    )
                    assert torch.equal(ac[:, dead_idx, 2:], torch.full_like(ac[:, dead_idx, 2:], -1.0)), (
                        f"{tag}: dead UAV RF power != -1.0"
                    )
                    if disc_dim > 0:
                        assert ad is not None
                        assert (ad[:, dead_idx] == 0).all(), f"{tag}: dead UAV route != SILENT(0)"

            # Verify exact zero actor gradient for dead UAVs
            if not share_param:
                # Independent actors: agent 2 & 5 are dead in all batch rows -> their actor grads MUST be 0
                agent.update_steps = 1  # Next update triggers actor update (step 2 % 2 == 0)
                # Hook to capture grads before step()
                captured_grads: List[torch.Tensor] = []
                hooks = [p.register_hook(lambda g, cg=captured_grads: cg.append(g.detach().clone())) for p in agent.actor.parameters()]
                try:
                    agent.update(b_dead)
                finally:
                    for h in hooks:
                        h.remove()
                assert len(captured_grads) > 0
                for g in captured_grads:
                    for dead_idx in (2, 5):
                        assert torch.equal(g[dead_idx], torch.zeros_like(g[dead_idx])), (
                            f"{tag}: dead agent {dead_idx} received non-zero actor grad max={g[dead_idx].abs().max()}"
                        )
            else:
                # Shared actor: if ALL agents in the batch are dead -> ALL actor grads MUST be exact 0
                all_dead = torch.zeros((16, N), dtype=torch.bool)
                b_all_dead = _make_synthetic_batch(
                    bsz=16, num_agents=N, obs_dim=obs_dim, cont_dim=cont_dim, disc_dim=disc_dim, alive_mask=all_dead
                )
                agent.update_steps = 1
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
                assert len(captured_grads_sh) > 0
                for g in captured_grads_sh:
                    assert torch.equal(g, torch.zeros_like(g)), (
                        f"{tag}: all-dead batch produced non-zero shared actor grad max={g.abs().max()}"
                    )

            # 3d. terminated vs truncated bootstrap difference
            # Make target_critic output a clear non-zero constant bias so target_q != 0
            with torch.no_grad():
                for m in agent.target_critic.modules():
                    if isinstance(m, nn.Linear) and m.out_features == 1:
                        m.bias.fill_(5.0)
                    elif hasattr(m, "out_features") and getattr(m, "out_features") == 1 and hasattr(m, "bias"):
                        m.bias.fill_(5.0)

            b_term = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.ones(16),
                truncated=torch.zeros(16),
            )
            b_trunc = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.zeros(16),
                truncated=torch.ones(16),
            )
            b_norm = _make_synthetic_batch(
                bsz=16,
                num_agents=N,
                obs_dim=obs_dim,
                cont_dim=cont_dim,
                disc_dim=disc_dim,
                seed=777,
                terminated=torch.zeros(16),
                truncated=torch.zeros(16),
            )
            snap = {k: v.clone() for k, v in agent.state_dict().items()}
            c_opt_snap = agent.critic_opt.state_dict()
            a_opt_snap = agent.actor_opt.state_dict()
            u_snap = agent.update_steps

            torch.manual_seed(999)
            m_term = agent.update(b_term)
            agent.load_state_dict(snap)
            agent.critic_opt.load_state_dict(c_opt_snap)
            agent.actor_opt.load_state_dict(a_opt_snap)
            agent.update_steps = u_snap

            torch.manual_seed(999)
            m_trunc = agent.update(b_trunc)
            agent.load_state_dict(snap)
            agent.critic_opt.load_state_dict(c_opt_snap)
            agent.actor_opt.load_state_dict(a_opt_snap)
            agent.update_steps = u_snap

            torch.manual_seed(999)
            m_norm = agent.update(b_norm)

            diff_term_trunc = abs(float(m_trunc["target_q_mean"].item()) - float(m_term["target_q_mean"].item()))
            diff_trunc_norm = abs(float(m_trunc["target_q_mean"].item()) - float(m_norm["target_q_mean"].item()))
            assert diff_term_trunc > 1.0, (
                f"{tag}: terminated vs truncated target_q_mean did not differ ({diff_term_trunc})"
            )
            assert diff_trunc_norm < 1e-5, (
                f"{tag}: truncated should bootstrap identically to normal (diff={diff_trunc_norm})"
            )

            # 3e. save() / load() exact state restoration
            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = Path(tmpdir) / "matd3.pt"
                agent.save(ckpt_path)
                ref_c, ref_d = agent.act(batch["obs"], explore=False)

                agent2 = CanonicalMATD3FP32(agent.cfg, device=DEVICE)
                agent2.load(ckpt_path, load_optimizers=True)
                assert agent2.update_steps == agent.update_steps
                for k, v in agent.state_dict().items():
                    assert torch.equal(v, agent2.state_dict()[k]), f"{tag}: state_dict mismatch on {k}"
                got_c, got_d = agent2.act(batch["obs"], explore=False)
                assert torch.equal(ref_c, got_c), f"{tag}: loaded actor continuous mismatch"
                if disc_dim > 0:
                    assert ref_d is not None and got_d is not None
                    assert torch.equal(ref_d, got_d), f"{tag}: loaded actor discrete mismatch"

    print("  [OK] CanonicalMATD3FP32 passed all 4 modes (act, 10 updates, alive-mask, dead-grad=0, term/trunc, save/load).")

__all__ = ['test_3_canonical_matd3']
