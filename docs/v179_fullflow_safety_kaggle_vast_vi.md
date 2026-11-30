# V179 — sửa và kiểm toán full flow (2026-11-30)

## Scope frozen
- Scenario V157: 6 UAV, 15 targets, 1 km x 1 km, 2D XY2, H1000, Warp DCF, DS evidence.
- Không sửa 6 frozen pins, reward, policy, optimizer, environment kernels và YAML. Sửa duy nhất launcher/tracking/validation/tests/notebook.
- Train20k completed episodes, E1024 B2048 CPU replay500k, Actor-only snapshots mỗi 100 vector steps, paired Val100 trên toàn Actor bank, chọn best bằng validation rank, Test1000 đúng một lần trên best.

## P0/P1 fixes
1. Remove incompatible --follow from V173 tracking command before sending to v176_tracking.py; tracking follows complete.marker internally.
2. Start Training only after tracker created sink_status.json and W&B/HF connection status is acceptable. Fail fast on tracker exit during Training/Val/Test.
3. Validate all 11 core + 4 DS completed-episode metric groups, all seven statistics and per-episode records. Refuse incomplete Val/Test.
4. Transient HF shard upload errors are recorded and retried while Training continues. At finalization verify every remote shard uploaded; verify Best/Final if model uploads enabled. Offline mode never claims remote success.
5. Distinguish post_training_stage_complete from fullflow_complete. Only fullflow_complete=true after Tracking exits zero; tracking finalization timeout configurable, default 900 seconds.
6. Safe post-training-only recovery from prior completed Training result and SHA-verified Actor bank. Reuses validation journal and immutable heldout Test1000 if present; never retrains.

## Vast commands
Dry-run (no training):
    python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --runs-dir /workspace/v179_runs

Run (billable; requires WANDB_API_KEY and HF_TOKEN in environment):
    python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --runs-dir /workspace/v179_runs --strict-hf --execute

Replace matd3 with masac or both as appropriate; both is SEQUENTIAL. Use --offline-ok only when accepting local-only W&B/HF files.

If Training has ALREADY finished and Val/Test/Tracking failed, recover WITHOUT new training:
    python scripts/gpu/v176_deferred_launch.py --algorithm matd3 --seed 44 --resume-post-training /workspace/v179_runs/EXISTING_RUN_DIR --strict-hf --execute

## Kaggle UI
Use the V179 notebook generated from tracked JSON template, not the old V9 notebook.

    python scripts/maintenance/export_v179_kaggle_notebook.py

Upload outputs/UAV_V179_FULLFLOW_KAGGLE_UI.ipynb to Kaggle UI. Source tree keeps only notebooks/UAV_V179_FULLFLOW_KAGGLE_UI.ipynb.json to honor the release invariant banning tracked .ipynb notebooks. Enable GPU and Internet in Kaggle Settings; add private WANDB_API_KEY and HF_TOKEN through Kaggle Secrets. Notebook clones the SAME branch/requirements as Vast, checks CUDA and source manifest, and runs the SAME V176 canonical launcher. First use RUN_FULL_FLOW=False (dry-run), then set True to launch.

Kaggle session/output limits may terminate a 20k episode run. No guarantee a full Train20k + all Val100 + Test1000 fits in one session. Preserve complete artifacts before session ends.

## Known limitations / gates NOT RUN
- No validated FULL-STATE TRAINING RESUME in the deferred Actor-only pipeline. Actor snapshots are inference weights, not optimizer/replay/Warp state. The post-training recovery added above does NOT resume Training.
- A previous full-state implementation requires approximately 32.8GiB disk budget with two copies of 500k replay. This is not guaranteed on Kaggle output; never claim a 20GB output partition supports crash-safe state replacement.
- Kaggle live GPU, new Train20k billable execution, W&B/HF authenticated remote upload and total 200+ checkpoint validation throughput are NOT RUN in this maintenance turn.
- Existing DS/network/safety GPU and regression tests prove bounded behavior, not convergence, zero faults under every workload, or paper-level performance.
- Per-packet PDR, delay p95 and physical collision event counts remain future research instrumentation. They are NOT new V179 metrics.
- Key success gate is supervisor_result.json fullflow_complete=true AND tracking_exit_code=0, not complete.marker alone.

## Self review
Risks tested: bad --follow CLI; tracker dies before GPU Training; tracker exit during child; missing 1 of 15 validation metrics; HF transient failure+retry and permanent pending rejection; offline sink; Kaggle notebook JSON/syntax; post-only recovery of completed Training. Tests using fake subprocesses do NOT prove RL Train20k. Reviewed by same assistant, not independent second AI.
