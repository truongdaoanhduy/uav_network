# V161 exact reproducibility

Git references:
- Frozen environment tag: `scenario-v157-v160-frozen-20261129` → `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`
- Validation / learner smoke source branch: `experiment/v161-validation-stream-actor2-gate-20261129` → `9f1628e276703808a94f8bffbc173fa1c8c0f896`
- Archive: `UAV_V161_FINAL_SCENARIO_TRAINING_VALIDATION_AUDIT_FULL_CODE_LOGS_20261129.zip`

After extraction, no Git repository required:

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
python3 scripts/maintenance/verify_source_manifests.py --check
python3 scripts/maintenance/check_project_policy.py --scope full
python3 -m compileall -q .
python3 -m pytest -q
python3 scripts/gpu/v157_launch.py --algorithm both --episodes 20000 --steps 1000 --offline-ok
# This launcher command prints the canonical plan; it does NOT run official training.
```

CPU E2E seeded missions:

```bash
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 44 --mode patrol --output /tmp/cpu_s44.json
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 45 --mode stationary --output /tmp/cpu_s45.json
python3 scripts/gpu/v158_scenario_cpu_e2e.py --seed 47 --mode aggressive --output /tmp/cpu_s47.json
```

Vast CUDA: install/activate a PyTorch+Warp environment compatible with NVIDIA drivers (test used `PyTorch2.7.1+cu118`, `Warp1.18.0`, RTX3060 12GiB):

```bash
python3 scripts/gpu/v161_training_path_smoke.py \
 --envs 8 --eval-episodes 8 --seed 44 --device cuda:0 --output /tmp/v161_actor2_heldout.json
python3 scripts/gpu/v161_e1024_replay_500k_microbench.py \
 --algorithms both --seed 44 --device cuda:0 --output /tmp/v161_e1024_r500k_b2048.json
python3 scripts/gpu/v98_warp_4096x900_endurance_gate.py \
 --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
 --envs 4096 --steps 1000 --seed 46 --device cuda:0 --motion gentle_patrol \
 --output /tmp/v161_e4096_h1000.json
```

The last script's historic filename contains `900` but the explicit command and output gate validate **1000 steps**. The E1024 benchmark does **not** fill all R500K replay entries and must never be cited as proof of saturation RSS or a full Pilot throughput estimate.

The V157 official launcher locks E1024/B2048/R500K, and the underlying CLI locks replay500K; `--execute` starts full/billable training and is intentionally **not invoked in this release**. Training has to be run with fresh output paths, suitable disk/RAM and explicit authorization.

Proof directories:
- `evidence/prepatch/`: original V160 failed test reproduction.
- `evidence/postpatch/`: targeted regression / manifest outputs / frozen tag push.
- `evidence/pytest/`: two full Ubuntu pytest passes.
- `evidence/gpu/from_vast/`: actual GPU JSON, log, exit status and per-run start/end metadata.
- `evidence/cpu/`: actual CPU end-to-end seed runs.
- `evidence/release/`: full no-Git cold extract tests and SHA validation.
- `report/V161_MACHINE_VERIFICATION.json`: checks hashes, tests, baseline unchanged.
- `input/V160_FULL_BASELINE_990_ITEMS.zip`: original complete V160 release.

Paper methodological limitations (from source): no claim of strict UavNetSim-v1 SimPy packet-event parity; no learned communications; no calibrated RF; no multi-seed converged MARL policy; no blanket no-bug guarantee.
