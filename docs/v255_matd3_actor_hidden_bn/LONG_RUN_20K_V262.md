# V262 (LỊCH SỬ) — V255 Actor-BN, 20.000 vector steps

**Đã được thay thế về thiết kế huấn luyện.** V263 sử dụng 20.000
**completed episodes**, tối đa 1.200 steps/episode:
[EPISODE_BUDGET_V263.md](EPISODE_BUDGET_V263.md).
Dữ liệu bên dưới chỉ ghi cấu hình chạy V262 trước đó.

## Active experiment

The new long-run command is separate from the original 160-step V255
smoke reproduction. It keeps exactly the original V254 rooftop world:
6 UAVs, 40 targets, 20 buildings, 7 blackouts, 1,200-step episodes.

| Parameter | Value |
|---|---|
| Algorithm | MATD3 canonical continuous with opt-in V255 two-hidden BN |
| Environments | 1,024 |
| Learner batch | 2,048 |
| Vector training steps | 20,000 |
| Transitions to collect | 20,480,000 |
| Update schedule | 1 per vector step after warmup and full batch |
| Learning starts | 1,024 transitions |
| Replay | 16,384 transitions, FP32 (same as V261) |
| Periodic validation | Every 2,000 steps; 4 episodes; seed 20044 |
| Final heldout | 4 episodes; seed 10044 |
| Checkpoints | Immutable model-only validation snapshots, best.pt, final.pt |
| Seed | 44 (optionally 45 in a separate run) |

To launch on Vast from repository root:

    PYTHON=/workspace/.venv-v250/bin/python \
      V255_SEEDS=44 bash scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh \
      /workspace/v262_v255_actor_bn_long20k

To preview the actual command without running:

    V255_DRY_RUN=1 bash scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh

## Remaining scientific / operational problems

- Full-state P02 resume is NOT implemented for the V255 Actor-BN variant.
  Model-only snapshots do not preserve Warp states, replay ring, RNG or full
  episode tracker. An interrupted 20k run cannot continue exactly.
- Replay stores only 16,384 transitions, not the once-discussed one million
  FP32 transitions; older samples are overwritten every 16 env-vector steps.
- 20k * 1,024 is 20.48M transitions, NOT 20k completed episodes.
- Saturation, 40-target success and convergence require real held-out metrics.
  The previously reported 60.335%/22.975% saturation came from 160-step runs,
  not this new schedule.
- A single seed and four held-out episodes cannot demonstrate statistical
  superiority to vanilla MATD3 or long-run convergence.

Only mark the run complete when the result JSON has status
V84_ROLLOUT_COMPLETED, world_steps 20000, integration_pass true, and
the final checkpoint exists. Progress and validation JSONL and
model-only checkpoints remain outside Git.
