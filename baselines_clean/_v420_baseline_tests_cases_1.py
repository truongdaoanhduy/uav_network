"""Retained test bodies extracted without changing their assertions."""
from baselines_clean._v420_baseline_tests_support import *

def test_1_strict_fp32_and_vram_estimator() -> None:
    # 1a. VRAM estimator for canonical 1M config
    vram = estimate_vram_bytes(
        num_envs=1024,
        time_capacity=977,
        num_agents=6,
        obs_dim=90,
        cont_dim=4,
        disc_dim=8,
        boundary_capacity=32768,
        privileged_dim=0,
        per_agent_reward=False,
    )
    gib = vram["total_bytes"] / (1024.0 ** 3)
    assert 2.15 <= gib <= 2.22, f"Expected ~2.185 GiB, got {gib:.6f} GiB ({vram})"

    # Verify exact byte count matches actual allocated tensors on a small buffer
    small_buf = GpuRingReplayFP32(
        num_envs=8,
        time_capacity=6,
        num_agents=6,
        obs_dim=20,
        cont_dim=4,
        disc_dim=8,
        boundary_capacity=16,
        privileged_dim=5,
        device=DEVICE,
    )
    _assert_all_floats_fp32(small_buf, "GpuRingReplayFP32")
    est = small_buf.estimate_vram_bytes()
    # Count ALL allocated ring tensors including pending-next and CUDA-safe
    # unique sink slots; previous reference omitted these allocations.
    actual_bytes=sum(t.numel()*t.element_size() for t in vars(small_buf).values()
                     if isinstance(t,torch.Tensor))
    assert est["total_bytes"] == actual_bytes, (
        f"estimate_vram_bytes ({est['total_bytes']}) != actual tensor bytes ({actual_bytes})"
    )

    # 1b. Strict FP32 across all 4 modes of MATD3 and MASAC
    for share_param in (True, False):
        for disc_dim in (0, 8):
            matd3 = CanonicalMATD3FP32(
                num_agents=6,
                obs_dim=24,
                cont_dim=4,
                disc_dim=disc_dim,
                hidden_dims=(64, 64),
                share_param=share_param,
                device=DEVICE,
            )
            _assert_all_floats_fp32(matd3, f"MATD3(share={share_param},disc={disc_dim})")

            masac = CanonicalMASACFP32(
                num_agents=6,
                obs_dim=24,
                cont_dim=4,
                disc_dim=disc_dim,
                hidden_dims=(64, 64),
                share_param=share_param,
                device=DEVICE,
            )
            _assert_all_floats_fp32(masac, f"MASAC(share={share_param},disc={disc_dim})")

    print(f"  [OK] VRAM estimator = {gib:.4f} GiB ({vram['total_bytes']:,} bytes); all tensors strict FP32.")


def test_2_lossless_ring_replay_wraparound_exactness() -> None:
    E, T, F_cap = 8, 6, 16
    N, D, C, K, P = 6, 16, 4, 8, 5
    num_steps = 15  # 2.5 full circular wraps of T=6!

    # Part A: Exactness with boundary count <= F (all samples valid)
    buf = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=D,
        cont_dim=C,
        disc_dim=K,
        boundary_capacity=F_cap,
        privileged_dim=P,
        device=DEVICE,
    )

    # Pre-construct deterministic ground truth for all 15 steps x 8 envs
    gt_obs: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_next_obs: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_priv: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_next_priv: Dict[Tuple[int, int], torch.Tensor] = {}
    gt_term: Dict[Tuple[int, int], float] = {}
    gt_trunc: Dict[Tuple[int, int], float] = {}
    gt_rew: Dict[Tuple[int, int], float] = {}

    # Maintain current env obs across steps (changes on reset after boundary!)
    cur_obs = torch.stack([_encode_unique_obs(0, e, N, D, tag=1.0) for e in range(E)], dim=0)
    cur_priv = torch.stack(
        [torch.full((P,), float(0 * 100 + e) + 0.25, dtype=torch.float32) for e in range(E)], dim=0
    )

    # Place 12 total boundary events across 15 steps (<= F=16), including across wrap steps 5->6 and 11->12
    boundary_schedule = {
        (1, 0): (1, 0),   # terminated
        (2, 3): (0, 1),   # truncated
        (4, 7): (1, 0),
        (5, 2): (0, 1),   # right at wrap boundary t=5 -> 0
        (5, 5): (1, 0),
        (6, 1): (0, 1),
        (8, 4): (1, 0),
        (10, 6): (0, 1),
        (11, 0): (1, 0),  # second wrap boundary t=5 -> 0
        (11, 7): (0, 1),
        (12, 3): (1, 0),
        (13, 5): (0, 1),
    }

    for s in range(num_steps):
        term = torch.zeros((E,), dtype=torch.uint8)
        trunc = torch.zeros((E,), dtype=torch.uint8)
        next_obs_step = torch.empty((E, N, D), dtype=torch.float32)
        next_priv_step = torch.empty((E, P), dtype=torch.float32)
        post_reset_obs = torch.empty((E, N, D), dtype=torch.float32)
        post_reset_priv = torch.empty((E, P), dtype=torch.float32)
        rew = torch.tensor([float(s * 10 + e) * 0.5 for e in range(E)], dtype=torch.float32)
        act_cont = torch.full((E, N, C), float(s) * 0.05, dtype=torch.float32)
        act_disc = torch.full((E, N), s % K, dtype=torch.uint8)

        for e in range(E):
            tm, tr = boundary_schedule.get((s, e), (0, 0))
            term[e] = tm
            trunc[e] = tr
            if tm or tr:
                # True pre-reset next_obs has tag=9.0; post-reset next episode obs has tag=2.0
                n_obs = _encode_unique_obs(s + 1, e, N, D, tag=9.0)
                n_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.75, dtype=torch.float32)
                r_obs = _encode_unique_obs(s + 1, e, N, D, tag=2.0)
                r_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.125, dtype=torch.float32)
            else:
                n_obs = _encode_unique_obs(s + 1, e, N, D, tag=1.0)
                n_priv = torch.full((P,), float((s + 1) * 100 + e) + 0.25, dtype=torch.float32)
                r_obs = n_obs
                r_priv = n_priv

            next_obs_step[e] = n_obs
            next_priv_step[e] = n_priv
            post_reset_obs[e] = r_obs
            post_reset_priv[e] = r_priv

            gt_obs[(s, e)] = cur_obs[e].clone()
            gt_next_obs[(s, e)] = n_obs.clone()
            gt_priv[(s, e)] = cur_priv[e].clone()
            gt_next_priv[(s, e)] = n_priv.clone()
            gt_term[(s, e)] = float(tm)
            gt_trunc[(s, e)] = float(tr)
            gt_rew[(s, e)] = float(rew[e].item())

        buf.add_step(
            obs=cur_obs,
            act_cont=act_cont,
            reward=rew,
            next_obs=next_obs_step,
            terminated=term,
            truncated=trunc,
            act_disc=act_disc,
            privileged=cur_priv,
            next_privileged=next_priv_step,
        )
        cur_obs = post_reset_obs
        cur_priv = post_reset_priv

    # All T steps (9..14) remain sampleable; frontier next_obs lives in pending buffer.
    assert buf.valid_time_steps == T == 6
    assert len(buf) == T * E == 48

    torch.manual_seed(2026)
    batch = buf.sample(batch_size=500)
    _assert_all_floats_fp32(batch, "replay.sample()")
    assert batch["valid_mask"].all(), "Expected all 500 samples valid when total boundaries (12) <= F (16)"

    seen_boundary = 0
    seen_normal = 0
    seen_wrap_t5 = 0
    for i in range(500):
        s = int(batch["obs"][i, 0, 0].item())
        e = int(batch["obs"][i, 0, 1].item())
        assert 9 <= s <= 14, f"Sampled invalid step s={s} (expected 9..14)"
        assert 0 <= e < E

        # Exact bitwise FP32 equality checks via int32 view!
        assert torch.equal(batch["obs"][i].view(torch.int32), gt_obs[(s, e)].view(torch.int32)), (
            f"obs bitwise mismatch at (s={s}, e={e})"
        )
        assert torch.equal(
            batch["next_obs"][i].view(torch.int32), gt_next_obs[(s, e)].view(torch.int32)
        ), f"next_obs bitwise mismatch at (s={s}, e={e})"
        assert torch.equal(batch["privileged"][i].view(torch.int32), gt_priv[(s, e)].view(torch.int32))
        assert torch.equal(
            batch["next_privileged"][i].view(torch.int32), gt_next_priv[(s, e)].view(torch.int32)
        )
        assert float(batch["terminated"][i].item()) == gt_term[(s, e)]
        assert float(batch["truncated"][i].item()) == gt_trunc[(s, e)]
        assert float(batch["reward"][i].item()) == gt_rew[(s, e)]

        if gt_term[(s, e)] > 0.5 or gt_trunc[(s, e)] > 0.5:
            seen_boundary += 1
        else:
            seen_normal += 1
        if s == 11:  # physical slot 11 % 6 == 5, wraps to next_t = 0
            seen_wrap_t5 += 1

    assert seen_boundary > 0 and seen_normal > 0 and seen_wrap_t5 > 0, (
        f"Expected boundary ({seen_boundary}), normal ({seen_normal}), and wrap t=5 ({seen_wrap_t5}) samples"
    )

    # Part B: Boundary ring overflow protection (push > F=16 boundary events)
    buf2 = GpuRingReplayFP32(
        num_envs=E,
        time_capacity=T,
        num_agents=N,
        obs_dim=D,
        cont_dim=C,
        disc_dim=K,
        boundary_capacity=F_cap,
        resample_passes=3,
        device=DEVICE,
    )
    gt_next_obs2: Dict[Tuple[int, int], torch.Tensor] = {}
    cur_obs2 = torch.stack([_encode_unique_obs(0, e, N, D, tag=1.0) for e in range(E)], dim=0)
    for s in range(num_steps):
        # 4 boundary events per step => 60 boundaries > F=16!
        term = torch.tensor([1 if e < 2 else 0 for e in range(E)], dtype=torch.uint8)
        trunc = torch.tensor([1 if 2 <= e < 4 else 0 for e in range(E)], dtype=torch.uint8)
        next_obs_step = torch.empty((E, N, D), dtype=torch.float32)
        post_reset_obs = torch.empty((E, N, D), dtype=torch.float32)
        for e in range(E):
            if term[e] or trunc[e]:
                next_obs_step[e] = _encode_unique_obs(s + 1, e, N, D, tag=9.0)
                post_reset_obs[e] = _encode_unique_obs(s + 1, e, N, D, tag=2.0)
            else:
                next_obs_step[e] = _encode_unique_obs(s + 1, e, N, D, tag=1.0)
                post_reset_obs[e] = next_obs_step[e]
            gt_next_obs2[(s, e)] = next_obs_step[e].clone()

        buf2.add_step(
            obs=cur_obs2,
            act_cont=torch.zeros((E, N, C), dtype=torch.float32),
            reward=torch.zeros((E,), dtype=torch.float32),
            next_obs=next_obs_step,
            terminated=term,
            truncated=trunc,
            act_disc=torch.zeros((E, N), dtype=torch.uint8),
        )
        cur_obs2 = post_reset_obs

    batch2 = buf2.sample(batch_size=500)
    valid_count = int(batch2["valid_mask"].sum().item())
    assert valid_count > 400, f"Too few valid samples after resampling: {valid_count}/500"
    for i in range(500):
        if not bool(batch2["valid_mask"][i].item()):
            continue
        s = int(batch2["obs"][i, 0, 0].item())
        e = int(batch2["obs"][i, 0, 1].item())
        assert torch.equal(
            batch2["next_obs"][i].view(torch.int32), gt_next_obs2[(s, e)].view(torch.int32)
        ), f"Overflow-protected next_obs mismatch at (s={s}, e={e})"

    print(
        f"  [OK] 2.5 wraps exact bitwise FP32 match on 500/500 samples "
        f"(boundary={seen_boundary}, normal={seen_normal}, wrap_t5={seen_wrap_t5}); "
        f"overflow test valid={valid_count}/500 all exact."
    )

__all__ = ['test_1_strict_fp32_and_vram_estimator', 'test_2_lossless_ring_replay_wraparound_exactness']
