# UAV Network — V254 / V255

**Clean, runnable research snapshot.** This branch contains the active UAV
simulation, the MATD3/MASAC learner code, the V255 hidden-BatchNorm Actor
variant, the configuration files needed to test it, and focused regressions.

This is the **cleanup branch only**: no changes are made to `main` or
`experiment/*`. All previous code, reports, plots and logs remain available
at the [preserved V258 commit](https://github.com/truongdaoanhduy/uav_network/tree/e8270a7e5fff0656b19155c1033a182f4c65220f).

## Scenario

| Field | Active setting |
| --- | --- |
| World | 1,000 × 1,000 m, 6 UAVs and a fixed GCS |
| Mission | **40 static targets**, 20 buildings and 7 blackout zones |
| Sensing | DS grid 20 × 20; Pd=0.90, Pf=0.10 |
| Flight | UAV altitude 100 m; buildings 110 m; 1,200 steps/episode |
| Network | DCF-inspired MAC, routing, fixed 0.1 W TX power |
| Control | Two continuous XY actions per UAV; safety shield |
| Learner | FP32; decentralized Actors, centralized twin Critics |

[Active rooftop YAML](research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_rooftop.yaml) ·
[legacy12 RF comparison YAML](research/zhang_xue/configs/scenario_v254_energy220k_h1200_h100_b20_t40_legacy12.yaml)

## Learner architecture

**V255 MATD3 + hidden BatchNorm**, six independent Actors, uses:

```text
Observation 553D
  → Linear(553,256) → BatchNorm1d(256) → ReLU
  → Linear(256,256) → BatchNorm1d(256) → ReLU
  → Linear(256,2) → Tanh → XY action
```

The vanilla MATD3 and MASAC algorithms remain available; hidden-BN is
**opt-in**, not the strict vanilla MATD3 baseline. The environment and
scientific source were not modified for this cleanup.

[Actor code](uav_network/algorithms/baselines/matd3_actor_hidden_bn.py) ·
[GPU runner](scripts/gpu/run_v81_real_rollout.py) ·
[Reproduce two GPU smoke seeds](scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh)

## Install and test

Use **one `requirements.txt` at the root** for Vast GPU; CPU and optional tracking profiles live in `requirements/`. Keep GPU and CPU in separate environments. Optional W&B/Hugging Face/plots: `python -m pip install -r requirements/extras.txt` after installing a runtime. See [installation](docs/INSTALL.md).

```bash
# Sandbox/CPU
python -m pip install -r requirements/cpu.txt
PYTHONPATH=.:src:research/zhang_xue/src python -m pytest -q tests

# Vast/NVIDIA GPU (from a different virtual environment)
python -m pip install -r requirements.txt
PYTHON=/path/to/cuda/python bash scripts/experiments/v255_matd3_actor_hidden_bn/reproduce.sh outputs/v255_smoke
```

The V255 smoke script runs **512 parallel environments × 160 steps**
per seed. It is *not* a long-run convergence experiment. Held-out tanh
saturation was **60.34%** for seed 44 and **22.97%** for seed 45
(|action| > 0.99 on live axes), and neither seed completed all 40 targets
in its four held-out episodes. See the
[V255 GPU test report](docs/v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md).
These measurements came from the experiment branch; they have not been
re-run on this clean branch.

## Directory map

| Folder | Current role |
| --- | --- |
| `research/zhang_xue/src/` | World dynamics, sensing, PHY/MAC and GPU environment |
| `research/zhang_xue/configs/` | Scenario YAMLs required by active tests |
| `uav_network/algorithms/` | MATD3/MASAC, Actor-BN, replay and Critics |
| `configs/learners/` | Algorithm parameters |
| `scripts/gpu/` | Training runner and its import dependencies |
| `scripts/experiments/` | Reproducible V254/V255 smoke and RF comparisons |
| `tests/` | Selected V240–V255 science/algorithm regression suite |
| `docs/` | Current installation, scenario and model documentation |

[Documentation index](docs/INDEX.md) ·
[How to access excluded historical files](docs/ARCHIVE.md)

No checkpoints, plots, raw GPU logs or experiment datasets are committed
to this cleaned tree. Generate artifacts under ignored `outputs/`.
