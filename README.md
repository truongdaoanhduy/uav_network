# UAV Network — MATD3 / MASAC baseline V419

V419 corrects the V418 audit findings RTB-01 (FP32 rectangle boundaries) and RTB-02 (busy retry polling). It preserves V418 choices: **pure Zhang/C3 mission reward, complete-policy cutoff evaluation, source-style overlapping DATA/direct ACK, and decode-time desired signal power**. The supplied Zhang paper is IEEE T-IV2024, DOI10.1109/TIV.2024.3352581; Eq.(16) uses MAX.

Keep seed44, 91D observations, XY plus three independently learned HELLO/DATA/ACK powers in0.025–0.1W, route8, eta0, frozen-position PHY per1s tick and no-shield energy preflight. The mission has6 UAVs+GCS,15 targets,10 buildings of110m height,3 blackouts on a1km map, UAV altitude100m. V418 and V417 locks remain immutable ancestry; V419 has its own active lock.

Read the [V419 scenario contract](docs/V419_RTB_FIXES_VI.md), [audit resolution](docs/V418_AUDIT_RESOLUTION_VI.md) and [Installation](docs/INSTALL.md). The maintained entrypoint is [unified_e2e_train_eval_2xt4.py](baselines_clean/unified_e2e_train_eval_2xt4.py); its historical filename does not require two GPUs or two seeds.

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/verify_scenario_lock_v419.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/run_baseline_regression_v419.py --output outputs/supported_baseline
```

For every remaining repository test, use `python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu`; that runner's filename is retained for compatibility. It freshly collects all tests, preserves failure exit codes and isolates large VRAM allocations. The baseline runner includes all retained selectors and V419 guards.

## V419 training-only profile (requested E1024/B2048/Replay1M/UTD4/Tau0.01)

Use the dedicated, **train-only** launcher. It pins the real Neighbor82 Warp
world, `--num-envs 1024`, `--batch-size 2048`, `--replay-capacity 1000000`,
`--utd 4`, **`--tau 0.01` (Polyak)**, seed44, 91D / 5 continuous / 8 discrete actions, horizon1000,
strict FP32, and **disables evaluation and test** (`--eval-envs 0 --eval-interval 0`).
It does not modify the frozen V419 scenario, actor/critic architecture,
raw mission reward or optimizer algorithm. The new `--tau` CLI is passed
into both learner configs and recorded in exact-resume checkpoints; it
changes the training source digest, so old exact-resume checkpoints are
not compatible with this revision. Reward normalization is not enabled by the canonical
MATD3/MASAC agents; do not confuse this with preserving the raw Zhang/C3 reward.

`--outer-steps` is **required** and counts *vector steps*, not completed
missions. For each vector step, 1024 new world transitions are collected;
after the first four warmup vector steps, the learner executes four minibatch
updates of 2048 samples (MATD3: 4 critic + 2 delayed actor updates; MASAC:
4 critic + 4 actor updates, subject to validity masks). The replay request
1,000,000 is rounded up to 977x1024 = 1,000,448 slots.

```bash
# Inspect the exact command without loading GPU dependencies:
python scripts/v419_train_only_utd4.py --outer-steps 200 --dry-run

# Launch TRAINING ONLY. Supply the actual vector-step budget explicitly:
python scripts/v419_train_only_utd4.py --algo matd3 --outer-steps 200 --device cuda:0
# MASAC: replace --algo matd3 with --algo masac.

# For long runs opt in to full-session recovery (expensive host RAM/disk):
python scripts/v419_train_only_utd4.py --algo matd3 --outer-steps 2000 \
  --checkpoint-interval 1000 --save-full-checkpoint
```

The profile additionally enables **six training convergence metrics**:
Zhang Fig.10/GCS episode return, GCS true targets, GCS DS uncertainty sum,
UAV safety-event count; plus **GCS matured PDR (%)** and **GCS E2E delay (ms)**.
PDR uses only valid fully-matured packet cohorts; E2E delay uses delivered
DATA in valid cohorts. Both use pooled packet denominators across each window,
not the average of per-episode ratios. Pending/invalid/zero-traffic cohorts
are marked `null` rather than silently assigned 0%. It writes `fig10_training_episodes.jsonl` (one raw
record per completed world-episode) and `fig10_training_windows.jsonl` (mean per
`--log-interval` vector steps; null when no completed episode). Per-episode
metrics are measured before world auto-reset and persisted in full-session
recovery checkpoints; GCS metrics come only from actual GCS beliefs. See
[`docs/V419_TRAIN_FIG10_GCS_METRICS_VI.md`](docs/V419_TRAIN_FIG10_GCS_METRICS_VI.md)
for formulas, definitions, scope and resume safeguards.

The profile always creates `outputs/v419_train_only/<algo>_seed<seed>/` and
saves a policy+optimizer checkpoint at normal completion. By default it does
**not** write full replay/world snapshots or periodic recovery checkpoints.
`--checkpoint-interval N` saves rolling full sessions every N vector steps;
`--save-full-checkpoint` saves a full session at normal completion. Use
`--resume-from FILE` with the same exact experiment contract to continue.
Evaluation and the held-out test are separate future stages, not run here.

The historical unified runner retains its CLI defaults (`--utd 2`, `--tau 0.005`, periodic
in-run eval) for existing experiments. Use this pinned profile for the newly
chosen UTD4 training contract; mixing it with the old CLI defaults would
change the experiment. `--outer-steps 200` is only a short demonstration,
**not** a 20,000-completed-episode run or evidence of convergence.

A real-world scale validation command (switch `--algo masac` for MASAC):

```bash
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 \
  --mode single_gpu --device cuda:0 --seed 44 --num-envs 1024 \
  --replay-capacity 1000000 --batch-size 2048 --utd 2 \
  --outer-steps 24 --warmup-outer-steps 4 --horizon 1000 \
  --obs-dim 91 --cont-dim 5 --disc-dim 8 \
  --eval-envs 0 --eval-interval 0 --log-interval 4
```

For full-policy evaluation, set `--eval-envs 2 --eval-interval 1000 --eval-horizon 1000 --eval-tail-silent-steps 0` and run at least1000 outer steps. For full checkpoints add `--checkpoint-dir outputs/session --save-full-checkpoint`; large replay snapshots require additional host RAM/disk. `--resume-from` must preserve the experiment contract and source digests. A V418 checkpoint is not an exact V419 session.

Evaluation reports cutoff PDR and unresolved DATA cohorts. Matured PDR is a separate nullable metric; it is never filled with0 simply because a terminal packet is younger than TTL. Training logs label cutoff PDR and pending TTL explicitly.

Historical modes remain unsupported. Original audit suggestions are not all valid fixes: changing MAX/SUM, adding arbitrary A2G losses or temporal cooldown changes the model. FP32 threshold-rounding and historical code-style debt are reported separately. Runtime checks do not establish policy convergence.

Install the pinned GPU runtime with `python -m pip install -r requirements.txt`.
For CPU use `python -m pip install -r requirements/cpu.txt`; optional tracking/plot tools use `python -m pip install -r requirements/extras.txt`.

### V419 Actor150 / Val100 / best-only Test1000 (seed44)

The active `scripts/v419_train_only_utd4.py` now captures immutable Actor-only
weights at vector steps `0,150,300,...,final` by default, without running
inline evaluation. Once training finishes, use
`scripts/v419_deferred_val100_test1000.py --bank-dir <run>/actor_bank` to
perform deterministic paired Val100 per snapshot, mission-first best selection,
and one held-out Test1000. Full-session checkpoints used for training recovery
remain separate (`--checkpoint-interval`). This flow does **not** turn on
W&B/HF uploads. See [full protocol and exact comparison to FASTGRID](docs/V419_ACTOR150_VAL100_TEST1000_VI.md).

### V419 Top20 training checkpoint candidates — selection only

The active V419 seed44 training preset additionally retains **up to 20
Actor-only checkpoints**, selected at each logging window by six training
metrics (GCS confirmed targets, safety events, GCS uncertainty, TTL-matured
PDR, E2E delay, episode return). Windows need >=8 completed episodes by
default. Best-model selection runs paired Val100 on both Actor150 snapshots
and any *nonduplicate* Top20 candidates, but W&B validation convergence
plots ONLY read the Actor150 `validation_snapshots.jsonl`. Top20 validation
records are isolated in `validation_top20_candidates.jsonl`; they never
appear on the W&B plot. Final held-out Test1000 is best-only.
An opt-in `scripts/v419_wandb_actor150_plots_only.py` uploads only numeric
plot scalars (no console/raw JSONL/weights); W&B online upload is NOT on by
default. See [V419 Top20 selection-only protocol](docs/V419_TOP20_TRAIN_SELECTION_ONLY_VI.md).

### V419 W&B 3 sections (Training / Evaluation / Test) — plot-only

Use `--wandb-online --wandb-project uav-v419` in the seed44 train-only
preset to show live `Training/*` scalar curves. After deferred Val100/Best/
Test1000, pass the same W&B flags to its evaluator, or run the independent
`scripts/v419_wandb_three_sections.py` uploader. All three phases resume
ONE persisted run ID in `wandb_three_sections_run.json`, with 3 W&B metric
sections. `Evaluation/*` reads **Actor150 only**; Top20 is excluded from all
convergence plots. `Test/*` contains only held-out best-policy KPIs and
bounded per-episode histogram bins. Nothing uploads raw JSONL, source code,
console text or model artifacts. Offline SDK verification via `--wandb-mode
offline` (training) or `--offline` (uploader). See
[W&B 3-section protocol](docs/V419_WANDB_TRAINING_EVALUATION_TEST_3_SECTIONS_VI.md).
