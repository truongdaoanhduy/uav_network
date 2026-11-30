# UAV Network — Multi-UAV Search & Evidence Delivery

**MATD3 · MASAC · NVIDIA Warp · Dempster–Shafer · UAV networking**

A research codebase for cooperative target search with six UAVs, decentralized continuous-motion policies, a shared evidence-delivery objective, and a simulated wireless network.

> **Current working branch: V179 (30 Nov 2026).** The scenario and learner contracts are frozen. Production orchestration has passed regression and process-integration tests, but a full **Train20k → Val100 → Best → Test1000** run has **not** been completed on either Vast or Kaggle. Treat this as research software, not a verified production training result.

[**Current V179 branch**](https://github.com/truongdaoanhduy/uav_network/tree/experiment/v179-fullflow-safety-kaggle-vast-20261130) · [**V179 changes and limitations**](docs/v179_fullflow_safety_kaggle_vast_vi.md) · [**Documentation index**](docs/INDEX.md)

## Current scenario

| Component | Frozen V157 / active V179 setup |
|:--|:--|
| Mission | 6 UAVs, 15 static targets, a 1,000 × 1,000 m world |
| Belief / sensing | Dempster–Shafer evidence, 20 × 20 map |
| Motion actions | **2 continuous actions per UAV: X and Y**; altitude fixed at 50 m |
| Horizon | 1,000 steps per episode |
| Communication | Warp network model with IEEE 802.11 DCF-inspired MAC; communication control remains non-learned |
| Learning | MATD3 or MASAC; decentralized actors and centralized critics |
| Canonical training plan | 1,024 parallel envs, batch 2,048, CPU replay 500,000, 20,000 completed episodes |

Scenario and learner fingerprints are checked before launch. The six pinned files are **not** part of the V179 presentation cleanup.

## Verification status

| Check | Verified state |
|:--|:--|
| Source manifests / frozen pins | Passed on V179 |
| Full Python regression on Vast | **1,174 passed, 7 skipped, 207 subtests passed** (30 Nov 2026) |
| Launcher/Tracking/Evaluator integration | Passed with real child processes and synthetic training/evaluation fixtures |
| Warp GPU smoke / scenario gates | Previously passed on RTX 3060; **not** a complete training run |
| Train20k → every Val100 → Best → Test1000 | **Not yet run end to end** on Vast or Kaggle |
| Authenticated W&B/Hugging Face uploads | **Not yet validated end to end** for V179 |
| Interrupted training resume | **Not supported** by Actor-only snapshots; post-training recovery is separate |

The completion gate is **`supervisor_result.json` with `fullflow_complete=true` and `tracking_exit_code=0`**; a single unit-test PASS or a `complete.marker` is not sufficient.

## Quick start

Run these commands from the repository root, with supported NVIDIA/CUDA/Python dependencies installed (see [`requirements.txt`](requirements.txt) and the [Vast environment audit](docs/V170_VAST_NEW_MACHINE_FINAL_REAUDIT_VI.md)).

**1. Check the source and tests (no training):**

```bash
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
python -m pytest -q
```

**2. Preview the actual V179 plan (no GPU training):**

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --offline-ok \
  --runs-dir outputs/v179_runs
```

**3. Start the complete experiment only when resources and credentials are ready.** The following is a **billable GPU operation**; do not add `--execute` just to inspect a plan.

```bash
python scripts/gpu/v176_deferred_launch.py \
  --algorithm matd3 --strict-hf \
  --runs-dir outputs/v179_runs --execute
```

Use `--algorithm masac` for MASAC, or `both` for sequential runs. Online tracking requires W&B and Hugging Face credentials in environment variables or a managed secret store; do **not** commit them to Git. See [V179 usage and recovery](docs/v179_fullflow_safety_kaggle_vast_vi.md) for the safety conditions.

### Kaggle notebook UI

The notebook is maintained as a JSON template because this repository deliberately excludes generated `.ipynb` files from Git:

```bash
python scripts/maintenance/export_v179_kaggle_notebook.py
```

Upload `outputs/UAV_V179_FULLFLOW_KAGGLE_UI.ipynb` to Kaggle. The notebook uses **the same V179 source and launcher** as Vast; `RUN_FULL_FLOW=False` is the default. Kaggle GPU execution and an uninterrupted 20k-episode run have **not** been certified.

## Repository map

| Path | Purpose |
|:--|:--|
| [`uav_network/`](uav_network/) | MATD3/MASAC algorithms, common learner components and evaluation helpers |
| [`research/zhang_xue/`](research/zhang_xue/) | UAV scenario, DS evidence, network and NVIDIA Warp implementation |
| [`research/zhang_xue/configs/`](research/zhang_xue/configs/) | Scenario configs including frozen V157 |
| [`scripts/gpu/`](scripts/gpu/) | Canonical training, checkpoint, validation and tracking launchers |
| [`scripts/maintenance/`](scripts/maintenance/) | Source manifests, governance checks and Kaggle notebook export |
| [`tests/`](tests/) | Regressions and fail-closed contract tests |
| [`docs/`](docs/) · [`audits/`](audits/) · [`reports/`](reports/) | Documentation, verification records and historical research evidence |
| [`notebooks/`](notebooks/) | Tracked Kaggle notebook template (not an old V9 training copy) |
| `outputs/` | Local logs, generated notebooks and model artifacts; **Git-ignored** |

## Documentation and history

Start with [**the documentation index**](docs/INDEX.md) for current V179 instructions and older scientific audits. The original long README, including historical V6–V121 release notes, was **preserved without edits** in [`docs/archive/README_HISTORICAL_BEFORE_V179_CLEANUP.md`](docs/archive/README_HISTORICAL_BEFORE_V179_CLEANUP.md).

Historical root files such as [`README_START_HERE_V128_VI.md`](README_START_HERE_V128_VI.md), [`V119_RELEASE_README_VI.md`](V119_RELEASE_README_VI.md), and [`V121_RELEASE_README_VI.md`](V121_RELEASE_README_VI.md) are retained for traceability; **their older scenario instructions do not override V179**.
