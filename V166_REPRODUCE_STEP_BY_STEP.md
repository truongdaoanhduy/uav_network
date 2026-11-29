# V166 reproduction: actual source, original upstream, CPU, Vast RTX3060, packet-event controls

## Pinned state and policy
Checkout V166 source branch experiment/v166-final-scenario-conflict-audit-20261130 SHA 322dd5208b9d5fbd05ac479d28c7ae27ad89b939, frozen tag scenario-v157-v160-frozen-20261129 at 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f. YAML and canonical SHA256 unchanged. Do not edit scenario or learner.

## On local Ubuntu Python environment
Use /home/aduy/miniconda3/bin/python and from source repo root:
    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
    python -m compileall -q .
    python scripts/maintenance/verify_source_manifests.py --check
    python scripts/maintenance/check_project_policy.py --scope full
    python -m pytest -q
Expected source manifest root704 research144; policy files706 zero violations; full pytest 970passed34skipped203subtests.

## Explicit prepatch to postpatch regression
    python -m pytest -q tests/test_v166_finite_rf_and_frozen_config.py tests/test_v166_learner_source_pin.py
Expected 18PASS with new guards; archival prepatch logs record 11FAIL/3PASS and 3FAIL/1PASS respectively.

## Frozen V157 launcher dry run
    python scripts/gpu/v157_launch.py --algorithm both --episodes 20 --offline-ok
This default does NOT execute billed training, checks all four frozen source pins (YAML, canonical, V147, V149). Only --execute begins training. Official runner refuses alternate --steps to YAML H1000 and scenario overrides.

## Original UavNetSim packet-event and TTL
    git clone https://github.com/Zihao-Felix-Zhou/UavNetSim /tmp/UavNetSim-v2
    git -C /tmp/UavNetSim-v2 checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
    for x in 0 1 2 4 5 6; do
       python scripts/gpu/v165_original_simpy_ttl_nodecount_matrix.py --upstream /tmp/UavNetSim-v2 --case ack_loss_312 --seed 7 --silent-radios "$x" --output /tmp/simpy_ttl_$x.json
    done
Original SimPy per-node TTL trace, ACK and PHY events in nested V165 source release. 2 radios:3 TTL drops; 6 or7 radio one-hop:0 TTL drops with same5 TX attempts. This does not prove multihop parity.

## Real CUDA on connected Vast RTX3060
    python scripts/gpu/v112_adverse_action_stress_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 1024 --steps 1000 --seed 44 --device cuda:0 --mode boundary_push --output /tmp/boundary.json
    python scripts/gpu/v112_adverse_action_stress_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 1024 --steps 1000 --seed 44 --device cuda:0 --mode command_churn --output /tmp/churn.json
    python scripts/gpu/v112_adverse_action_stress_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 1024 --steps 1000 --seed 44 --device cuda:0 --mode random_exploration --output /tmp/random.json
    python scripts/gpu/v98_warp_4096x900_endurance_gate.py --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml --envs 4096 --steps 1000 --seed 46 --device cuda:0 --motion gentle_patrol --output /tmp/e4096.json
    python scripts/gpu/v161_training_path_smoke.py --device cuda:0 --envs 8 --eval-episodes 4 --seed 44 --output /tmp/learner.json
All V166 experiments directly ran RTX3060, PASS. The v98 script has historical 900 in filename but takes explicit --steps 1000 and YAML V157 H1000; inspect JSON for exact steps.

## Audit source paths and machine output
- reports/V166_MACHINE_45_ISSUES_ROOTCAUSES.json includes 45 source SHA-indexed issues, severity, classification, status, causes, effects, remedies, evidence.
- reports/V166_45_ISSUE_REGISTER_DETAILED_VI.md human-readable table + per-entry detail.
- reports/V166_MACHINE_FINAL_GATE.json entire V166 test evidence.
- evidence/prepatch failures; evidence/pytest full suites; evidence/gpu/from_vast original logs and JSON.
- release ZIP_MEMBER_SHA256.json file for hash of every member, and outer ZIP .sha256.
- Nested V165 full history contains V164 discussion, original pinned SimPy test scripts, and V163/V162/V161/V160 full code and logs.

## Scientific statements NOT proven
Not a formal proof of no possible bugs; not field measured PDR; not full UavNetSim event-exact parity; not end-to-end learning convergence; not official IEEE802.11 full compliance. Pilot 2000–3000 episodes and five-seed 20K training NOT run as part of this issue audit.
