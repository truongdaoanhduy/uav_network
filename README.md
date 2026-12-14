# UAV Network — MATD3 / MASAC baseline V416

Active profile confirmed by the user on 14 December 2026: **single seed 44, 91D observation, five continuous actions, three independently learned RF powers capped at 0.1 W, eta=0, frozen-position PHY within each 1 s tick**.

The mission has 6 UAVs + GCS, 15 targets, 10 buildings and 3 blackouts on a 1,000×1,000 m map, with UAV altitude 100 m. The default production reward is GCS C3 strict and safety uses the no-shield soft-penalty model with energy preflight.

Read the [V416 fixes and validation](docs/V416_BASELINE_CLOSURE_VI.md), then the [current contract and run commands](docs/ACTIVE_BASELINE_V415_VI.md). The maintained entrypoint is [unified_e2e_train_eval_2xt4.py](baselines_clean/unified_e2e_train_eval_2xt4.py); despite its historical filename it defaults to one GPU and one seed. The effective scientific settings are checked against [the explicit YAML](research/zhang_xue/configs/production_v395_neighbor82_effective_contract.yaml).

Install `requirements.txt` for Vast GPU or `requirements/cpu.txt` for CPU in separate environments. Optional plotting/tracking dependencies remain in `requirements/extras.txt`. See [Installation](docs/INSTALL.md). Then run from the repository root:

```bash
export PYTHONPATH=.:research/zhang_xue/src:baselines/matd3_masac/src
python scripts/maintenance/run_baseline_regression_v415.py --junitxml=/tmp/uav_v415_regression.xml
```

The [explicit regression inventory](tests/active_baseline_v415.json) covers the supported baseline and additional optional-mode regression checks. Bare `python -m pytest -q` still includes historical contracts; its failures are reported separately and are not relabeled as passes.

Historical modes remain in the repository for traceability and are unsupported. The previous V267/hidden-BN README is preserved [in the archive](docs/archive/README_V267_HISTORICAL_20261214.md). Its settings are not the current baseline. MATD3/MASAC short-run validation does not establish trained-policy convergence.
