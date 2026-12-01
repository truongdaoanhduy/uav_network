# V190 — Lossless TRAINING episode logs, selectable 32/64/128, V183 EVAL audit

## Scope, source lineage, scientific restrictions

- Active branch: `experiment/v190-lossless-episode-logging-eval-audit-20261201` (from V189).
- Locked canonical V157 scenario, safety shield, network PHY/MAC, MATD3/MASAC learner, reward, frozen scenario/learner SHA pins remain unchanged; this patch is only observational.
- **DOES NOT** backfill or synthesize V183's 6 old aggregated TRAINING points; finished `v1767ad3ed22d163` has no immutable per-completed-training-episode HF archive.
- New V190 logging only applies to **fresh runs with V190 source**; archived HF/W&B from finished runs are never overwritten. Do not infer policy convergence from interpolated/smoothed curves.

## Why FASTGRID and V9 had many training samples

Old `e079eace` (Git SHA `1346ad47bf7ab711e9d16fb0270c72ba7c52d330`) uses per-episode records and sends `episode/return` every 32 episodes; a return-mean window of 64. FASTGRID `59042708` (Git SHA `12bf3eadc29b53596e19a93e0169f2fbd76671b1`) sends episode checkpoints every 32 and averages every 32. V183 instead only writes completed-episode means after sparse progress aggregation; the run has six W&B TRAINING return points. All use many environments; one vector step is **4,096 env transitions**, not one episode.

## V190 TRAINING: recorded schema and aggregation (implemented)

- `episode_metrics_v87.CompletedEpisodeTracker` records the **exact done env IDs BEFORE autoreset**, without changing reward/physics/actor.
- `run_v151_episode_rollout.py` in opt-in mode invokes `EpisodeWindowJournal.capture()` immediately after every `record_step_world`, not only after `--log-interval 100`.
- Raw immutable `result.episodes.jsonl`: `episode_index` (real completion order, can exceed requested 20k due 4096-env overshoot), `env_id`, `vector_step`, `true_transition_count`, `policy_version` (optimizer update counter at collection time), and all 15 already-observed per-episode metrics including return, discovery, delivery, coverage, DS, safety and battery.
- `result.episode_windows.jsonl`: independent **non-overlapping** windows 32,64,128, with count, end episode and full provenance, mean/std for each metric. Late short windows tagged with actual count. At 20,000 exact completed episodes, counts 625/313/157; if actual total overshoots, counts change accordingly.
- Existing HF ZIP archiver (`v151_tracking.py`, `v174_tracking.py`) uploads both streams with byte offsets and SHA256 manifest; raw episodes **not** sent to W&B to avoid 20,000 W&B rows.
- W&B uses real `train/window32/return_mean`, `train/window64/gcs_delivery_pct_mean`, `train/window128/local_target_discovery_pct_mean` and matching std/count; `time/train_episodes` and `time/true_transitions` both retained. No artificially interpolated data.
- `scripts/gpu/v190_hf_episode_rebuild.py` downloads RAW ZIPs from HF, verifies ZIP hash, contiguous byte range and raw SHA256, restores exact raw JSONL, and computes any desired window size such as `48`, `100`, `256` **without GPU or training**.
- `scripts/maintenance/v190_wandb_episode_window_selector.py` updates six TRAINING charts of the existing Personal Workspace only after it verifies `train/window<N>` keys **exist** in the selected run. It backs up workspace before `--apply`; all EVAL, TEST, Runs Table fields untouched.

## How to run safely (no GPU was used in this patch)

A new Kaggle notebook was exported:

`/home/aduy/Downloads/UAV_V190_E4096_B8192_R500K_T4X2_LOSSLESS_EPISODES.ipynb`

It clones V190 branch; both `--episode-observability` and `--episode-window-sizes 32,64,128` are explicit in command; `RUN_FULL_FLOW=False` by default so users explicitly opt into billable training. GPU0 NVIDIA Warp, GPU1 PyTorch learner, CPU RAM FP32 500k replay or non-tmpfs disk mmap depending on original V183 auto-memory preflight, frozen scenario remains pinned.

After a **new run** finishes, to reaggregate arbitrary windows from HF:

```bash
python scripts/gpu/v190_hf_episode_rebuild.py \
  --run-id <NEW_V190_RUN_ID> --windows 32,64,128,48,100 \
  --raw-output /tmp/newrun.episodes.jsonl \
  --windows-output /tmp/newrun.window_rebuild.jsonl
```

Once a **new run** has actually logged all 6 W&B core metrics, switch just six TRAINING charts (reversible view editing):

```bash
python scripts/maintenance/v190_wandb_episode_window_selector.py \
  --run-id <NEW_V190_RUN_ID> --window 64
# after reviewing dry-run, add --apply to change six core charts
```

Do **not** use the selector with finished V183: its window metrics do not exist and the selector correctly refuses.

## EVAL: V183 already contains everything needed for FASTGRID-style checkpoint plots

Read-only HF/W&B audit script: `scripts/maintenance/v190_verify_v183_eval_snapshots.py`.

- Dataset `duy95/uav-search-diagnostics`, run `v1767ad3ed22d163`, scenario `v157/matd3/seed-44`.
- 5 immutable HF validation ZIPs with SHA256 manifests contain **51 distinct Val100 records** for steps `0,100,...,4900,4999`; each has 100 deterministic evaluation episodes, same seed **100044** and comparison_paired=true.
- 51 actor model files, each archived file SHA-prefix matches `model_snapshot_sha256` of corresponding Val100 record, 51 unique hashes; separate best, final and Test1000 artifacts.
- W&B `validation/return/mean` has 51 real checkpoint values, all 51 **numerically identical** to HF archived values (tolerance 1e-7), with X `time/true_transitions`.
- Validation records include full `episode_records` lists per checkpoint and 15 metrics in mean/median/IQM/std; enough for trustworthy after-training EVAL charts. **No need to rerun Val100** to plot checkpoint trends.
- **This is deferred paired validation AFTER training**, not online evaluation during training; never relabel it as online. FASTGRID/V9 may use different evaluation/selection schedules, so no guarantee identical plot shape or direct numeric comparability.

Verified audit report on the user's sandbox: `/home/aduy/Downloads/V190_V183_EVAL_51_SNAPSHOT_AUDIT.json`.

## Verification criteria before expensive TRAIN20k on GPU

- CPU test: all 4,096 worlds completing simultaneously => 4,096 raw records with exact env_id, policy_version, vector_step; no duplicates; 128/64/32 window groups for first 4096; mean/std exact parity with offline rebuild.
- Synthetic HF ZIP shard archive restoration; fail closed for missing byte spans, checksum mismatch, already present output; no invented values.
- Full source manifest/policy checks + regression suite. **Cannot claim GPU/Warp or Kaggle fullflow readiness until running a real 4,096-env smoke to first 32 completed episodes and W&B/HF readback.**
- Audit log no secret values, no W&B run writes or actual GPU training performed in this patch.
