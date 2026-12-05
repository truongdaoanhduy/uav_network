# V265 — Kaggle T4 x2, MATD3 Actor-BN, compact FP32 replay, 20K episodes

This is the active **training launcher** configuration. It restores the
operational settings of the earlier V208 Kaggle two-T4 plan but preserves
the **V254 rooftop scenario** and **V255 Actor-BN**. Configuration and
successful short tests do NOT imply a completed 20,000-episode run.

| Parameter | Active V265 setting |
|---|---|
| Model | V255 MATD3 with two hidden BatchNorm layers |
| Scenario | V254: 6 UAVs, 40 targets, 20 buildings, 7 blackout circles |
| Episode horizon | 1200 environment steps; early termination possible |
| Stop | At least 20000 completed episodes |
| Max vector steps | 24000; fail if target unmet |
| Environments / batch | 1024 / 2048 |
| Replay capacity | 524288 transitions (~500K) |
| Replay | V196 CUDA Compact FP32, exact 553D observation storage |
| World GPU | cuda:0 (Kaggle first T4) |
| Learner and replay GPU | cuda:1 (Kaggle second T4) |
| Updates/vector step | 4 |
| Learning starts | 131072 transitions (128 vector steps) |
| Precision | FP32, TF32 override off, no AMP |
| Sparse final next-obs pool | 65536 joint states, stored FP32 |
| Validation | 4 episodes every 2000 vector steps; final heldout 4 |
| Checkpoint | Model-only, no full-state resume with Actor-BN |
| Default seed | 44; 45 optional as a separate run |

Kaggle with T4 x2, after cloning/installing requirements, from repo root:

    V255_DRY_RUN=1 bash scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh

    V255_SEEDS=44 PYTHON=python bash \
      scripts/experiments/v255_matd3_actor_hidden_bn/train_20k.sh \
      /kaggle/working/v265_20kepisodes

Dry-run does NOT run training. The second command DOES train; it is
not automatically executed by this source release. The script refuses
to overwrite preexisting progress files. Do not expect exact resume:
the full-state Actor-BN checkpoint is not implemented.

V255_WORLD_DEVICE and V255_LEARNER_DEVICE are test-only environment
overrides. Release defaults use the two separate Kaggle GPUs.
The historical reproduce.sh smoke script is unchanged and still uses
the small ordinary FP32 replay for quick regression checks.

## Memory and correctness

Current ordinary TensorReplayBuffer at R524288 requires ~25.97 GiB on
one GPU and cannot fit one T4 16 GiB. V208 exact-FP32 compact replay
stores a joint observation once, reconstructs centralized state and
links consecutive next observations while retaining exact terminal
next observations in the sparse pool. Total at R524288, E1024,
final capacity65536 is about 7.36 GiB GPU1; runtime enforces an
additional 4 GiB learner VRAM reserve before allocation. Two T4 cards
do NOT pool their VRAM.

The sparse pool is finite and must fail closed if exhausted; do not
silently drop data or downgrade to FP16. The preflight is not proof
of Kaggle end-to-end 20K training, speed or convergence.

V208 was V157, 15 targets, H1000 and vanilla MATD3/MASAC; V265 is
**V254, 40 targets, H1200, Actor-BN**, preserving all science kernels.
Val4/Test4 remain unchanged from V263 (not V208's Val100/Test1000).
Actor saturation and full-state resume are separate outstanding work.
