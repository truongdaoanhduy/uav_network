"""Retained test bodies extracted without changing their assertions."""
from baselines_clean._v420_unified_tests_support import *

@pytest.mark.parametrize(
    "fn_name,fn",
    [
        ("masac.radial_tanh_squash_and_log_det", radial_tanh_squash_and_log_det),
    ],
)
def test_radial_tanh_jacobian_finite_difference_and_stability(fn_name: str, fn: Any) -> None:
    """Numerical central finite-difference Jacobian vs analytical log_det_xy across r in [1e-6, 5.0]."""
    radii = np.concatenate(
        [
            np.geomspace(1e-6, 1e-2, 20),
            np.linspace(0.02, 5.0, 40),
        ]
    )
    angles = np.linspace(0.0, 2.0 * math.pi, len(radii), endpoint=False)
    ux = radii * np.cos(angles)
    uy = radii * np.sin(angles)
    u_np = np.stack([ux, uy], axis=-1)

    # Analytical in strict FP32
    u_fp32 = torch.tensor(u_np, dtype=torch.float32)
    a_xy, log_det_analytical = fn(u_fp32)
    assert a_xy.dtype == torch.float32
    assert log_det_analytical.dtype == torch.float32
    assert torch.isfinite(a_xy).all() and torch.isfinite(log_det_analytical).all()
    norms = torch.linalg.vector_norm(a_xy, dim=-1)
    assert (norms < 1.0).all(), f"{fn_name}: norm >= 1.0 found: {norms.max().item()}"

    # Central finite-difference Jacobian in FP64
    def map_fp64(u: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(u, axis=-1, keepdims=True)
        scale = np.where(r > 1e-12, np.tanh(r) / np.where(r > 1e-12, r, 1.0), 1.0)
        return u * scale

    eps = 1e-6
    ex = np.array([eps, 0.0], dtype=np.float64)
    ey = np.array([0.0, eps], dtype=np.float64)
    da_dx = (map_fp64(u_np + ex) - map_fp64(u_np - ex)) / (2.0 * eps)
    da_dy = (map_fp64(u_np + ey) - map_fp64(u_np - ey)) / (2.0 * eps)
    det_fd = da_dx[:, 0] * da_dy[:, 1] - da_dx[:, 1] * da_dy[:, 0]
    assert np.all(det_fd > 0.0)
    log_det_fd = np.log(det_fd)

    max_abs_err = float(np.max(np.abs(log_det_analytical.numpy() - log_det_fd)))
    assert max_abs_err < 1e-4, f"{fn_name}: max_abs_err={max_abs_err:.3e} >= 1e-4"

    # Zero-NaN backward at u=(0,0) and extreme u=(50,0)
    u_edge = torch.tensor(
        [[0.0, 0.0], [1e-7, -1e-7], [50.0, 0.0], [-40.0, 30.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    a_edge, ld_edge = fn(u_edge)
    assert torch.isfinite(a_edge).all()
    assert torch.isfinite(ld_edge).all()
    loss = a_edge.sum() + ld_edge.sum()
    loss.backward()
    assert u_edge.grad is not None and torch.isfinite(u_edge.grad).all(), (
        f"{fn_name}: non-finite gradient at edge points: {u_edge.grad}"
    )


@pytest.mark.parametrize("share_param", [True, False])
def test_canonical_masac_radial_disk_5_updates(share_param: bool) -> None:
    """CanonicalMASACFP32(xy_geometry='radial_disk') runs 5 updates with zero NaN/Inf and ||a_xy|| < 1."""
    torch.manual_seed(17)
    cfg = MASACConfig(
        num_agents=4,
        obs_dim=24,
        cont_dim=4,
        disc_dim=8,
        hidden_dims=(64, 64),
        share_param=share_param,
        alive_obs_idx=0,
        xy_geometry="radial_disk",
    )
    agent = CanonicalMASACFP32(cfg, device="cpu")
    _assert_all_fp32(agent, f"CanonicalMASACFP32(radial_disk, share={share_param})")

    batch = _make_synthetic_batch(bsz=32, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=8, seed=7)
    cont, disc = agent.act(batch["obs"], explore=True)
    assert cont.dtype == torch.float32
    xy_norm = torch.linalg.vector_norm(cont[..., :2], dim=-1)
    assert (xy_norm < 1.0).all(), f"radial_disk violated unit disk: max_norm={xy_norm.max().item()}"
    assert disc is not None

    for step in range(5):
        b = _make_synthetic_batch(bsz=32, num_agents=4, obs_dim=24, cont_dim=4, disc_dim=8, seed=100 + step)
        metrics = agent.update(b)
        for k, v in metrics.items():
            assert torch.isfinite(v).all(), f"Non-finite metric {k}={v} at step {step}"
    for pname, p in agent.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite param {pname} after 5 updates"


def test_gpu_ring_replay_boundary_telemetry_normal_and_overflow() -> None:
    """Verify boundary_overflow_count and last_valid_sample_ratio under normal & overflow stress."""
    E, T, N, O, C, D, F = 8, 12, 3, 10, 4, 8, 16
    replay = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
        resample_passes=0,  # disable resampling to directly observe overwritten ratio
        device="cpu",
    )

    # Exact VRAM byte accounting check
    est = estimate_vram_bytes(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
    )
    actual_bytes = sum(
        v.numel() * v.element_size() for v in vars(replay).values() if isinstance(v, torch.Tensor)
    )
    assert actual_bytes == est["total_bytes"], f"VRAM mismatch: actual={actual_bytes} vs est={est['total_bytes']}"

    # Phase 1: Normal regime (<= F boundary writes -> overflow_count == 0, valid_ratio == 1.0)
    obs = torch.zeros((E, N, O), dtype=torch.float32)
    act_c = torch.zeros((E, N, C), dtype=torch.float32)
    act_d = torch.zeros((E, N), dtype=torch.uint8)
    rew = torch.ones((E,), dtype=torch.float32)
    zeros_u8 = torch.zeros((E,), dtype=torch.uint8)
    ones_u8 = torch.ones((E,), dtype=torch.uint8)

    for step in range(4):
        next_obs = torch.full((E, N, O), float(step + 1), dtype=torch.float32)
        term = ones_u8 if step in (1, 3) else zeros_u8  # 2 * 8 = 16 == F boundaries (no overflow)
        replay.add_step(obs, act_c, rew, next_obs, term, zeros_u8, act_disc=act_d)
        obs = next_obs

    t_dev = replay.boundary_telemetry_tensors()
    assert t_dev["boundary_overflow_count"].dtype == torch.int64
    assert t_dev["last_valid_sample_ratio"].dtype == torch.float32
    assert int(t_dev["boundary_overflow_count"].item()) == 0

    b_norm = replay.sample(64)
    assert b_norm["valid_mask"].all()
    tele_norm = replay.boundary_telemetry()
    assert tele_norm["boundary_overflow_count"] == 0.0
    assert tele_norm["last_valid_sample_ratio"] == pytest.approx(1.0, abs=1e-6)

    # Phase 2: Overflow stress (> F boundary writes -> overflow_count > 0, valid_ratio < 1.0)
    for step in range(4, 10):
        next_obs = torch.full((E, N, O), float(step + 1), dtype=torch.float32)
        replay.add_step(obs, act_c, rew, next_obs, ones_u8, zeros_u8, act_disc=act_d)
        obs = next_obs

    tele_ovf = replay.boundary_telemetry()
    # Total boundaries = 16 + 6*8 = 64; overflow = 64 - 16 = 48
    assert tele_ovf["boundary_ptr"] == 64.0
    assert tele_ovf["boundary_overflow_count"] == 48.0

    b_ovf = replay.sample(512)
    tele_after = replay.boundary_telemetry()
    expected_ratio = float(b_ovf["valid_mask"].to(torch.float32).mean().item())
    assert tele_after["last_valid_sample_ratio"] == pytest.approx(expected_ratio, abs=1e-5)
    assert tele_after["last_valid_sample_ratio"] < 1.0

    # State dict roundtrip preserves telemetry exactly
    sd = replay.state_dict()
    replay2 = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=O,
        cont_dim=C,
        disc_dim=D,
        boundary_capacity=F,
        resample_passes=0,
        device="cpu",
    )
    replay2.load_state_dict(sd)
    assert replay2.boundary_telemetry() == tele_after

    # Reset clears telemetry cleanly
    replay2.reset()
    tele_reset = replay2.boundary_telemetry()
    assert tele_reset["boundary_overflow_count"] == 0.0
    assert tele_reset["last_valid_sample_ratio"] == 1.0
    assert tele_reset["samples_drawn"] == 0.0


def test_empirical_obs_normalizer_fp32_welford_and_state_dict() -> None:
    """EmpiricalObsNormalizerFP32: strict FP32, Welford accuracy, masking, exclude_indices, state_dict."""
    torch.manual_seed(42)
    obs_dim = 12
    norm = EmpiricalObsNormalizerFP32(obs_dim, eps=1e-2, clip=5.0, exclude_indices=[0, 11], device="cpu")
    _assert_all_fp32(norm, "EmpiricalObsNormalizerFP32")

    chunks = [torch.randn((17, 4, obs_dim), dtype=torch.float32) * 3.0 + 7.5 for _ in range(5)]
    masks = [(torch.rand((17, 4)) > 0.25) for _ in range(5)]

    for x, m in zip(chunks, masks):
        norm.update(x, mask=m)

    all_x = torch.cat([x.reshape(-1, obs_dim) for x in chunks], dim=0)
    all_m = torch.cat([m.reshape(-1) for m in masks], dim=0)
    valid_x = all_x[all_m]

    expected_mean = valid_x.mean(dim=0)
    expected_var = valid_x.var(dim=0, unbiased=False)
    assert torch.allclose(norm.mean, expected_mean, atol=1e-4, rtol=1e-4)
    assert torch.allclose(norm.var, expected_var, atol=1e-3, rtol=1e-3)
    assert float(norm.count.item()) == float(valid_x.shape[0])

    # Excluded indices must pass through untouched; others clipped to [-5, 5]
    probe = torch.randn((4, 3, obs_dim), dtype=torch.float32) * 100.0
    out = norm.normalize(probe)
    assert out.dtype == torch.float32
    assert torch.equal(out[..., 0], probe[..., 0])
    assert torch.equal(out[..., 11], probe[..., 11])
    assert out[..., 1:11].abs().max().item() <= 5.0 + 1e-6

    # state_dict / load_state_dict exact roundtrip
    norm2 = EmpiricalObsNormalizerFP32(obs_dim, eps=1e-2, clip=5.0, exclude_indices=[0, 11], device="cpu")
    norm2.load_state_dict(norm.state_dict())
    assert torch.equal(norm.normalize(probe), norm2.normalize(probe))


def test_return_scaled_reward_normalizer_fp32_and_state_dict() -> None:
    """ReturnScaledRewardNormalizerFP32: strict FP32, exact G_r recursion, done reset, state_dict."""
    torch.manual_seed(99)
    E, gamma, g_max, eps = 16, 0.99, 10.0, 1e-8
    rn = ReturnScaledRewardNormalizerFP32(num_envs=E, gamma=gamma, g_max=g_max, eps=eps, device="cpu")
    _assert_all_fp32(rn, "ReturnScaledRewardNormalizerFP32")

    g_ref = torch.zeros((E,), dtype=torch.float32)
    g_max_ref = 0.0
    g_history = []
    for _ in range(10):
        r = torch.randn((E,), dtype=torch.float32) * 2.0 + 1.0
        done = (torch.rand((E,)) > 0.7).to(torch.float32)
        rn.update(r, done)
        transition_return = gamma * g_ref + r
        g_max_ref = max(g_max_ref, float(transition_return.abs().max().item()))
        g_history.append(transition_return.clone())
        g_ref = torch.where(done.bool(), torch.zeros_like(transition_return), transition_return)

    all_g = torch.cat(g_history, dim=0)
    expected_var = float(all_g.var(unbiased=False).item())
    expected_denom = max(math.sqrt(expected_var + eps), g_max_ref / g_max)

    assert torch.allclose(rn.G_r, g_ref, atol=1e-5)
    assert float(rn.G_r_max.item()) == pytest.approx(g_max_ref, rel=1e-5, abs=1e-5)
    assert float(rn.get_scale().item()) == pytest.approx(expected_denom, rel=1e-4, abs=1e-4)

    r_test = torch.tensor([1.0, -2.5, 4.0], dtype=torch.float32)
    scaled = rn.scale(r_test)
    assert scaled.dtype == torch.float32
    assert torch.allclose(scaled, r_test / expected_denom, rtol=1e-4, atol=1e-4)

    # state_dict / load_state_dict roundtrip
    rn2 = ReturnScaledRewardNormalizerFP32(num_envs=E, gamma=gamma, g_max=g_max, eps=eps, device="cpu")
    rn2.load_state_dict(rn.state_dict())
    assert torch.equal(rn.scale(r_test), rn2.scale(r_test))
    assert torch.equal(rn.G_r, rn2.G_r)

__all__ = ['test_radial_tanh_jacobian_finite_difference_and_stability', 'test_canonical_masac_radial_disk_5_updates', 'test_gpu_ring_replay_boundary_telemetry_normal_and_overflow', 'test_empirical_obs_normalizer_fp32_welford_and_state_dict', 'test_return_scaled_reward_normalizer_fp32_and_state_dict']
