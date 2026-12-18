# UAV Network — selected V423 BatchNorm + corrected MAC

The owner-selected architecture now uses BatchNorm for shared MATD3/MASAC
and the V422 no-route MAC correction, with V421 closed contact. Pre-Tanh
remains **zero for both algorithms**; reward and action mappings stay unchanged.

Use [the V423 baseline and CPU diagnostics](docs/SELECTED_BASELINE_V423_VI.md),
configs/baselines/selected_v423.yaml and scripts/run_selected_baseline.py.
CPU comparison uses an explicit reduced budget and does not replace production
Eval4000/Val100/Test1000. V423 GPU pooling/Actor150/Top20 is not wired here;
CUDA requests fail instead of silently falling back to the old architecture.

V421/V422 entrypoints and the lower-level commands below are historical
reproduction paths. Scenario locks and prior results remain immutable.

The baseline is seed 44, 6 UAVs plus GCS, 15 targets, 10 buildings, 3 blackouts,
a 1 km map and altitude 100 m. Actors receive 91D decentralized observations,
choose XY and independently learned HELLO/DATA/ACK powers (0.025–0.1 W), and
select one of 8 routing actions. FP32, Zhang MAX/C3, eta=0, frozen positions
within each one second PHY tick, and cutoff PDR without a drain phase remain fixed.

See [Installation](docs/INSTALL.md), [V420 audit decisions](docs/V420_VERIFIED_AUDIT_VI.md)
and the [Actor150 / Val100 / Test1000 protocol](docs/V419_ACTOR150_VAL100_TEST1000_VI.md).
Runtime tests establish implementation behavior; short runs do not establish convergence.

## Verify the installation

Use Python 3.10–3.12 and separate CPU/GPU virtual environments. On Linux x86_64:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt        # GPU
# CPU instead: python -m pip install -r requirements/cpu.txt
python -m pip install -r requirements/extras.txt # W&B/HF, compression, plotting
python -m pip check
bash setup.sh --check-only
python scripts/maintenance/verify_scenario_lock_v420.py --check
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/run_baseline_regression_v420.py --output outputs/supported_baseline
```

For every repository test, first install `python -m pip install -r requirements/test_full.txt`, then use
`python scripts/maintenance/run_full_regression_v417.py --output outputs/full_cpu`.
This historical filename is a fresh collector that preserves failures and
runs allocation-heavy tests in separate processes. `bash setup.sh --test` uses it too.

## Train, recover, validate and test

The train-only preset fixes E1024/B2048/Replay1M/UTD4/tau0.01, seed44,
horizon1000 and Actor stride150. Replay allocation rounds to 1,000,448 slots.
Evaluation is a separate process. `outer-steps` counts vector steps; it does
not count completed episodes. No reward normalization is enabled in this agent path.

```bash
python scripts/v419_train_only_utd4.py --algo matd3 --outer-steps 200 --dry-run
python scripts/v419_train_only_utd4.py --algo matd3 --outer-steps 200 \
  --device cuda:0 --checkpoint-dir outputs/matd3_seed44 --compress-logs
# Use --algo masac and a different checkpoint directory for MASAC.
```

For recovery, opt in to `--checkpoint-interval N --save-full-checkpoint` and
continue with `--resume-from FILE` under the same experiment/source contract.
Full replay/world snapshots require substantial host RAM and disk. Continuing
a finalized run forks a new output directory and preserves the old history.

The preset saves Actor-only weights at steps 0,150,300,...,final and up to 20
training-selected candidates. Actor-only files cannot resume full training.
After the bank is finalized:

```bash
python scripts/v419_deferred_val100_test1000.py \
  --bank-dir outputs/matd3_seed44/actor_bank --device cuda:0 \
  --eval-batch-envs 100 --compress-logs
```

Each periodic Actor gets paired Val100. Extra Top20 candidates participate only
in model selection. Only the validation winner gets held-out Test1000. Episode seeds and maps stay fixed across batch packing under the independent-seed protocol.
Cached results also require the declared Actor inference context and source identity;
GPU validation and test use the canonical 40x100 Actor layout.
The reported PDR excludes unresolved cohorts from matured PDR; pending counts
and nullable latency are retained rather than replaced by fake zero values.

## Diagnostics and online logs

Training persists learner losses, Q/target Q, entropy/alpha, gradient and TD-error
statistics, action saturation and physical RF power, reward components, energy,
safety and network counters. Reward subcomponents are not added twice.
`--compress-logs` rotates recoverable `.jsonl.zst` shards and Parquet/Zstd tables.
Journal readers reconstruct compressed history for resume and chart rebuilding.

For optional W&B, add `--wandb-online --wandb-project PROJECT --wandb-entity ENTITY`
to training and deferred evaluation. Training, Evaluation and Test share one run;
Top20 candidates do not produce convergence points. Network failures retain local data.

For optional HF, add `--hf-log-repo OWNER/PRIVATE_DATASET` (which also enables
compression). `--hf-upload-interval-s` defaults to 900 and `--log-archive-bytes`
to 8 MiB. Credentials come from the SDK/environment, outside source and Git.
Only approved compressed logs/indexes are uploaded; model/source files are excluded.
Review the persisted delivery status when the network is unavailable.

Thực nghiệm MATD3 chống bão hòa trước tanh `1e-3` được tách riêng: [hợp đồng và lệnh chạy](docs/MATD3_PRETANH_EXPERIMENT_V420_VI.md). Profile baseline vẫn mặc định hệ số0.
