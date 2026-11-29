# V165 — Reproduce origin UavNetSim SimPy / capture OFF ON / Vast CUDA and freeze proof

## Source lineage

- Frozen original: Git scenario-v157-v160-frozen-20261129, commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f. DO NOT edit it.
- V165 ablation source branch: experiment/v165-capture-opt-in-upstream-parity-20261130, commit f8f67a50a92e925548481e61a80d209c94abbabc.
- Upstream author original UavNetSim v2.0.0: https://github.com/Zihao-Felix-Zhou/UavNetSim, pin c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
- Original V164 user ZIP contains only a Python reference and one unittest. Its SHA256 is 326cc6d001b440cf46e42ad47deba29808628368341a16e8bcb098d079e1a3ae.

## Prepare Python and Warp

Use Python with NVIDIA Warp v1.18.0, PyTorch 2.7.1+CUDA and SimPy, NumPy, pytest, YAML. Warp CPU probes work without NVIDIA driver; CUDA probes require a CUDA-enabled host. Ubuntu validation used /home/aduy/miniconda3/bin/python. Vast used /workspace/uav_network_v149_audit/.venv/bin/python with RTX3060 12GB.

Clone V165 source and set the following from repository root:

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"

## Replay source/CPU contracts and complete tests

    python -m compileall -q .
    python scripts/maintenance/verify_source_manifests.py --check
    python scripts/maintenance/check_project_policy.py --scope full
    python -m pytest -q

Expected source root702 + research144 manifests; 704 tracked project-policy files 0 violations; full pytest 952 passed,34 skipped,203 subtests passed on Ubuntu.

## Reproduce upstream ORIGINAL SimPy TTL matrix (n node count)

    git clone https://github.com/Zihao-Felix-Zhou/UavNetSim.git /tmp/UavNetSim_original
    git -C /tmp/UavNetSim_original checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
    for silent in 0 1 2 4 5 6; do
      python scripts/gpu/v165_original_simpy_ttl_nodecount_matrix.py \
        --upstream /tmp/UavNetSim_original --case ack_loss_312 --seed 7 \
        --silent-radios "$silent" --output "/tmp/original_ttl_silent_$silent.json"
    done

This uses **actual untouched original CsmaCa, Channel, Phy, DataPacket, Drone.receive, Greedy** classes in a controlled SimPy harness. Network has 1 data sender, 1 receiver and silent nodes. 5 DATA attempts, MAC ACK counts for 2/3/4/6/7/8 total radios are 2/3/4/5/5/5. This is not an actual original 6-UAV search scenario or original Sionna RT.

## Reproduce actual Warp CPU packet capture (not Python reference)

    for case in OFF ON SWAP_OFF SWAP_ON EQUAL_ON SINGLE_OFF SINGLE_ON ACK_ON; do
      # See evidence/cpu/name.json for command arguments and motion geometry.
      # Example: far sender0, near sender1, identical first CW slot:
      python scripts/gpu/v165_capture_ablation_actual_warp_probe.py \
        --case collision_312 --device cpu --cw-mode upstream \
        --enable-strongest-capture --output /tmp/v165_capture_on_cpu.json
    done

Finer examples:
    python scripts/gpu/v165_capture_ablation_actual_warp_probe.py --case collision_312 --device cpu --cw-mode upstream --output /tmp/v165_off.json
    python scripts/gpu/v165_capture_ablation_actual_warp_probe.py --case collision_312 --device cpu --cw-mode upstream --enable-strongest-capture --output /tmp/v165_on.json
    python scripts/gpu/v165_capture_ablation_actual_warp_probe.py --case collision_312 --device cpu --cw-mode upstream --swap-senders --enable-strongest-capture --output /tmp/v165_swap.json
    python scripts/gpu/v165_capture_ablation_actual_warp_probe.py --case collision_312 --device cpu --cw-mode upstream --equal-power --enable-strongest-capture --output /tmp/v165_equal.json

For RTX3060 use --device cuda:0. Results in evidence/gpu/from_vast were produced from the **exact committed V165 source SHA**. GPU and CPU packet-event JSON agree on every key except device.

## CUDA large-world FREEZE regression and opt-in ablation, same seed

    python scripts/gpu/v98_warp_4096x900_endurance_gate.py \
      --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
      --envs 4096 --steps 1000 --seed 46 --device cuda:0 \
      --motion gentle_patrol --output /tmp/v165_frozen_default.json

    python scripts/gpu/v165_capture_mission_endurance_gate.py \
      --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
      --envs 4096 --steps 1000 --seed 46 --device cuda:0 \
      --motion gentle_patrol --output /tmp/v165_capture_off.json

    python scripts/gpu/v165_capture_mission_endurance_gate.py \
      --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
      --envs 4096 --steps 1000 --seed 46 --device cuda:0 \
      --motion gentle_patrol --enable-strongest-capture \
      --output /tmp/v165_capture_on.json

Original V98 launcher uses implicit capture OFF and must match all V163 output fields except elapsed/time throughput. Opt-in V165 runner adds explicit mode and network MAC counters. All 3 achieved zero safety failure, zero packet event overflow, zero nonfinite and zero reward ledger error in reported tests.

Do not misinterpret the 23 million stats_gcs sum across 4096 envs as unique target confirmations (9,334 in the sampled test), nor use one seed and fixed gentle_patrol to assert learned policy improvement.

## Actual learner + Warp CUDA smoke before Pilot

    python scripts/gpu/v161_training_path_smoke.py --device cuda:0 --envs 8 \
      --eval-episodes 4 --seed 44 --output /tmp/v165_actor2_heldout.json

This runs MATD3 delay=2 and MASAC real PyTorch update against Warp CUDA world, then held-out four full 1000-step episodes each on a non-default torch stream. It is a **small optimizer smoke**, not a 2000-3000 episode pilot or a 5-seed training study.

For eventual Pilot: retain frozen YAML, vary only algorithm (MATD3/MASAC) with seed44, equal replay/batch/update budgets and heldout seeds, collect forensic.optimizer.jsonl critic/actor grad L2, MASAC alpha mean, actor action saturation, safety shield, delivery/coverage, MAC retries/drops, and checkpoint provenance. Run capture OFF baseline and capture ON ablation as **separate identities**. Be careful: E1024 with replay R500000 holds only ~488 vector steps, less than one 1000-step horizon; use a documented ablation rather than silently modifying runtime training recipe. This release DID NOT run a long pilot.

## Paper terminology

Do not write "exact SimPy UavNetSim port", "original PHY parity for all events", "field-calibrated channel", "IEEE 802.11 standards-conformant PHY", "zero bugs in every topology", or "convergence proven". True scope: controlled original SimPy experiments, same-slot capture opt-in Warp PHY surrogate, strong CPU/GPU regression, frozen baseline valid under tested conditions, remaining scientific assumptions explicitly documented.
