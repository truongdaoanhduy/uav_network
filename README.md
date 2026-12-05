# UAV Network — Multi-UAV Search & Evidence Delivery

**Active research setup (05 Dec 2026): V267 formula-FoV altitude-50m scenario + V255 MATD3 Actor with two hidden BatchNorm layers.**

The repository models cooperative target search by six UAVs, Dempster–Shafer belief updates, and delivery of discovered evidence to a ground control station over a simulated wireless network. [Full documentation index](docs/INDEX.md) · [V255 GPU evidence and limitations](docs/v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md).

## Current mission: V267 (selected preset)

| Component | Active setting |
|:--|:--|
| Scenario | 1,000 × 1,000 m, 6 UAVs, **40 static targets** |
| Environment | **20 randomized rectangular buildings**, **7 blackout zones**, no separate no-fly zone |
| Geometry | 50 m fixed UAV altitude, 50 m FoV radius, 110 m building height; GCS at origin, launch radius 150 m |
| Sensing | 20 × 20 DS map, Pd = 0.90, Pf = 0.10, target confirmation ≥ 0.90 |
| Motion | 2 continuous XY actions/UAV, constrained to [-1, 1] before the safety shield |
| Networking | HELLO-DV routing and DCF-inspired MAC; fixed 0.1 W TX power and event-driven local communication selection |
| Time / precision | 1,200 simulation steps/episode; FP32 learner (`amp_mode: off`) |

The **active scenario preset** is [`scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml`](research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml). The [frozen V266 50m static-FoV profile](research/zhang_xue/configs/scenario_v266_energy220k_h1200_h50_r50_b20_t40_rooftop.yaml) and [frozen V254 rooftop profile](research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml) and its [`legacy12` RF ablation](research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_legacy12.yaml) are historical references, not V266 defaults.

Blackouts and obstacles represent different effects and may overlap; do not treat them as interchangeable objects. The obstacle-dependent RF parameters are **experimental scenario choices**, not claims of site-calibrated propagation. See the [V266 altitude/FoV decision](docs/V266_ALT50_FOV50_SENSOR_SOURCE_AUDIT_VI.md) and [historical V254 geometry and RF audit](docs/v254_40_targets/ACTUAL_GPU_AUDIT_VI.md). This setup differs from the older V157 and V179 missions; **do not pool their results as a single MDP**.

## Current learner: V255 MATD3 + Actor hidden-BN

The **selected MATD3 variant** has six independent actors with the following network per UAV:

```text
Observation(553)
 → Linear(553,256) → BatchNorm1d(256) → ReLU
 → Linear(256,256) → BatchNorm1d(256) → ReLU
 → Linear(256,2) → Tanh → XY motion action
```

The centralized twin critics, TD3 target-policy smoothing, delayed policy updates, and replay semantics remain unchanged. The canonical **vanilla MATD3 and MASAC are preserved** for reference; BatchNorm is enabled only with `--matd3-actor-hidden-bn`. It is an **architectural ablation, not the strict vanilla baseline**. The V248 one-hidden-BN/scale experiment remains separate.

- [V255 actor implementation](uav_network/algorithms/baselines/matd3_actor_hidden_bn.py)
- [CUDA experiment runner](scripts/gpu/run_v81_real_rollout.py)
- [V267 formula-derived FoV smoke reproduction](scripts/experiments/v267_formula_fov/reproduce.sh)
- [Historical V266 fixed-radius smoke launcher](scripts/experiments/v266_alt50_fov50/reproduce.sh)
- [Historical V255 100m smoke launcher (unchanged)](scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh)
- [BN behavior, checkpoint restrictions and test contracts](docs/v255_matd3_actor_hidden_bn/README_VI.md)

## Setup and verify

Install **one** runtime profile from the repository root, in separate virtual environments:

| Profile | Install command |
|:--|:--|
| [Vast GPU](requirements.txt) (PyTorch +cu118) | `python -m pip install -r requirements.txt` |
| [Sandbox CPU](requirements/cpu.txt) (PyTorch +cpu) | `python -m pip install -r requirements/cpu.txt` |

Only **one requirements file at the repository root**. Optional [W&B/Hugging Face/plotting](requirements/extras.txt) uses `python -m pip install -r requirements/extras.txt` after either runtime install. Older Kaggle notebooks built for the former all-in-one requirements may need this extra install before running. Historical logs are unchanged. [Installation](docs/INSTALL.md).

Verify source and tests:

```bash
python scripts/maintenance/verify_source_manifests.py --check
python scripts/maintenance/check_project_policy.py --scope full
PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q \
  tests/test_v253_20_buildings.py \
  tests/test_v254_40_targets.py \
  tests/test_v255_matd3_actor_hidden_bn.py \
  tests/test_v256_main_active_contract.py
```

**V267 GPU smoke command** (requires CUDA; not yet run on this new scenario):

```bash
PYTHON=/path/to/cuda/python bash scripts/experiments/v267_formula_fov/reproduce.sh outputs/v266_smoke
```

The **V267 MATD3 smoke launcher (untested learner on GPU)** uses two seeds, **1,024 parallel environments**, 160 vector steps, **batch size 2,048**, and four held-out episodes per seed. It remains a **quick training/integration test**, not a convergence run. A **historical V255 (100m-altitude) 4-step GPU preflight** at 1,024 envs / batch 2,048 passed integration and safety gates (3 learner updates); the older full smoke/evaluation measurements below were obtained with **512 envs / batch 256**, and have **not** been reproduced at 1,024 / 2,048. The original V254 `random20` benchmark is a separate non-training experiment and is unchanged.

## V255 active long-run: 20,000 completed episodes (V263)

The V265 Kaggle profile restores exact FP32 compact replay with
524288 capacity, four learner updates per step and 131072
learning-start transitions, world on cuda:0 and learner/replay on cuda:1.
See [V267 FoV formula, GPU checks and paper audit](docs/V267_FOV_FORMULA_GPU_SCIENCE_AUDIT_VI.md) · [V268 110m roof target reachability and GCS delivery audit](docs/V268_BUILDING110_REACHABILITY_GPU_AUDIT_VI.md) · [V269 PHY/DS/blackout pretraining audit](docs/V269_PRETRAIN_PHY_DS_BLACKOUT_REVIEW_VI.md) · [V270 paper-guided paired PHY GPU ablation](docs/V270_PHY_PAPER_GPU_CHOICE_VI.md) · [V271 SINR shadowing/multipath GPU trial](docs/V271_SINR_SHADOW_MULTIPATH_GPU_TRIAL_VI.md) · [historical V266 scene](docs/V266_ALT50_FOV50_SENSOR_SOURCE_AUDIT_VI.md) and [historical V265 T4 budget details](docs/v255_matd3_actor_hidden_bn/KAGGLE_T4_500K_V265.md).

The [V267 fixed-altitude, formula-FoV episode-budget launcher](scripts/experiments/v267_formula_fov/train_20k.sh)
keeps the **V267 40-target, 20-building scenario**, MATD3 hidden-BN,
**1,024 parallel environments**, and **batch size 2,048**. Training
ends after **at least 20,000 genuinely completed episodes**, with **at
most 1,200 steps per episode**. A 24,000-vector-step protective ceiling
is not a training goal; simultaneous completions may overshoot the
episode target by up to 1,023.

The old V262 20,000-vector-step GPU run and 160-step smoke remain
historical results, not proof of a 20,000-episode run. See the
[V263 episode protocol](docs/v255_matd3_actor_hidden_bn/EPISODE_BUDGET_V263.md).
Actor-BN still uses model-only checkpoints, without full-state resume.

## Verified results and scientific limitations

On Vast RTX 3060, both V255 smoke runs completed with 159 critic updates, 79 actor updates and no recorded safety failure. The last active regression recorded **242 GPU tests passed** and the corresponding Sandbox CPU suite **183 passed, 59 skipped**. These counts refer to **specific selected test suites**, not the entire repository.

**Historical V255 tanh saturation was present** in held-out inference (about **60.34%** of live action axes for seed 44, **22.97%** for seed 45, threshold `|a| > 0.99`). Neither seed achieved full 40-target mission success in its four held-out episodes. **Convergence, long-run comparison with vanilla, full-state BN resume, and production deployment are not established.** Model-only checkpoints and GPU logs are kept outside Git. [Raw numerical evidence](docs/v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md).

## Repository hygiene

The active scenario and Actor are listed above; versioned GPU logs, plots,
earlier runners and old evidence are **historical**, not alternative
current entrypoints. [V258 whole-tree audit](docs/v258_repository_hygiene/MAIN_HYGIENE_AUDIT_VI.md)
records 392 historical artifacts still tracked by Git; all new generated outputs
must go under gitignored outputs/, not docs/ or scripts/.

## Repository organization

| Path | Responsibility |
|:--|:--|
| [`research/zhang_xue/`](research/zhang_xue/) | Active DS, scene geometry, RF/MAC, shield and Warp runtime |
| [`research/zhang_xue/configs/`](research/zhang_xue/configs/) | Active V254 and historical scenario presets |
| [`uav_network/algorithms/`](uav_network/algorithms/) | MATD3/MASAC learners, exact V255 Actor-BN variant, critics, replay |
| [`scripts/gpu/`](scripts/gpu/) | Actual GPU training and evaluation runner |
| [`scripts/experiments/v255_matd3_actor_hidden_bn/`](scripts/experiments/v255_matd3_actor_hidden_bn/) | Reproducible selected smoke setup |
| [`tests/`](tests/) · [`.github/workflows/`](.github/workflows/) | Automated tests and CI governance |
| [`docs/`](docs/) · [`audits/`](audits/) · [`reports/`](reports/) | Historical evidence and scoped findings; **not** active settings by default |
| `outputs/` | Local training/checkpoints/artifacts; deliberately Git-ignored |

[Main promotion and cleanup scope](docs/v256_main_release/RELEASE_CHECKLIST_VI.md).

Previous V179 workflows and earlier experiments remain accessible in [historical documentation](docs/INDEX.md) and Git history. They must not silently override the selected V254/V255 settings. **Protected `main` is maintained by the repository owner; development and release checks are performed on separate branches before fast-forward updates.**
