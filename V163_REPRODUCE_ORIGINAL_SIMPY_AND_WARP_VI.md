# V163 Reproduce — original UavNetSim SimPy vs Warp CUDA

**Source original:** https://github.com/Zihao-Felix-Zhou/UavNetSim pinned at c2703f24eb58cdb557a5f67ded5c7b0368a964ed, declared 2.0.0.

**Source UAV project:** git branch experiment/v163-upstream-simpy-mac-packet-trace-20261129, commit be6efa1ef89ff823816fa487c5d7e5e99d346ccb. Frozen tag scenario-v157-v160-frozen-20261129 untouched.

## 1. Source checksum / code policy / CPU tests in unpacked ZIP

    cd source
    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
    python3 scripts/maintenance/verify_source_manifests.py --check
    python3 scripts/maintenance/check_project_policy.py --scope full
    python3 -m compileall -q .
    python3 -m pytest -q

Expected after installing matching PyTorch/Warp/pytest dependencies: **929 passed, 34 skipped, 203 subtests passed**.

## 2. Pin and compile actual upstream demo scene (separate directory)

    git clone https://github.com/Zihao-Felix-Zhou/UavNetSim.git /tmp/uavnetsim_original
    git -C /tmp/uavnetsim_original checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
    cd /tmp/uavnetsim_original
    python3 main.py compile-scene scenarios/default_scene.json --output artifacts/scene --no-osm2world

Real Python package requirements: simpy, numpy, scipy, pydantic, shapely, etc. For A2A mode no live SionnaRT and no online scene ray tracing required.

## 3. Original REAL SimPy packet-event probes, not cleanroom DES

    cd /PATH/TO/V163_UNZIPPED/source
    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src:$PWD/scripts/gpu"
    for case in single_1024 single_312 collision_312 ack_loss_312; do
      python3 scripts/gpu/v163_original_simpy_packet_event_probe.py \
        --upstream /tmp/uavnetsim_original --case "$case" \
        --output "/tmp/v163_upstream_${case}.json"
    done

The harness executes upstream original mac/csma_ca.py, phy/phy.py, phy/channel.py, entities/packet.py, routing/greedy/greedy.py, entities/drone.py, with a controlled fixed-position fixture. It is not full UAV source setup; original full Simulator is tested separately below. All original raw source files hashes are embedded in the output JSON. Controlled normal 1024B default payload lasts **4328 microseconds**; matched Warp 20B payload lasts 312 microseconds.

Original SimPy packet cases are deterministic for the pinned version. A2A LoS uses original PHY.

## 4. Original complete upstream Simulator with upstream scene + Greedy + GaussMarkov3D

    for seed in 44 45 46; do
      python3 scripts/gpu/v163_original_full_simpy_a2a_trace.py \
        --upstream /tmp/uavnetsim_original --seed "$seed" --nodes 3 \
        --duration-s 2.0 --output "/tmp/v163_original_full_${seed}.json"
    done

Expected seed-specific event counts 316/325/216 and DATA generated 36/32/30. This is **3 UAV/2 seconds** upstream demo scene, not V157 6-UAV 1km² network mission.

## 5. Real Warp MAC event traces on NVIDIA GPU and optionally CPU

    for case in single_312 collision_312 ack_loss_312; do
      python3 scripts/gpu/v163_warp_gpu_packet_event_probe.py \
        --device cuda:0 --case "$case" --cw-mode upstream \
        --output "/tmp/v163_warp_gpu_${case}.json"
    done

For explicit standard/Warp backoff behavior:

    python3 scripts/gpu/v163_warp_gpu_packet_event_probe.py \
      --device cuda:0 --case single_312 --cw-mode frozen \
      --output /tmp/v163_warp_standard_backoff.json

This probe drives real WarpCompressedRadioNetworkV67 GPU state. It sets LCG initial preimages to reproduce the first and second Python backoff outcomes under controlled RNG. It does NOT modify the source, kernel, scenario YAML or learner. Non-default MAC queue/traffic and fixed-position links are test controls only.

## 6. Compare actual original SimPy vs actual Warp output

    mkdir -p /tmp/v163_upstream /tmp/v163_warp
    cp /tmp/v163_upstream_single_312.json /tmp/v163_upstream/single_312.json
    cp /tmp/v163_upstream_single_1024.json /tmp/v163_upstream/single_1024.json
    cp /tmp/v163_upstream_collision_312.json /tmp/v163_upstream/collision_312.json
    cp /tmp/v163_upstream_ack_loss_312.json /tmp/v163_upstream/ack_loss_312.json
    cp /tmp/v163_warp_gpu_single_312.json /tmp/v163_warp/single_312.json
    cp /tmp/v163_warp_gpu_collision_312.json /tmp/v163_warp/collision_312.json
    cp /tmp/v163_warp_gpu_ack_loss_312.json /tmp/v163_warp/ack_loss_312.json
    python3 scripts/gpu/v163_compare_original_simpy_vs_warp.py \
      --upstream-dir /tmp/v163_upstream --warp-dir /tmp/v163_warp \
      --output /tmp/v163_original_vs_gpu.json

**Expected output is not a global equality PASS.** It reports single-data ACK matching timestamps, simultaneous packet capture not matching, retry/TTL mismatch. If these expected deviations vanish, the test fails so they cannot be silently called parity.

## 7. Real GPU full-mission E4096×1000 frozen baseline gate

    python3 scripts/gpu/v98_warp_4096x900_endurance_gate.py \
      --scenario research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml \
      --envs 4096 --steps 1000 --seed 46 --device cuda:0 \
      --motion gentle_patrol --output /tmp/v163_E4096_H1000.json

Historical filename includes 900 but flag runs 1000. Compare V162 and V163 same seed **20 environment-result fields** equal, with elapsed seconds/world-step throughput varying.

## 8. What was not performed

- No packet-level full mission parity 6 UAV×1000 using original upstream scene, original A2A (neither supports same DS/GCS scenario out of box).
- No active SionnaRT real-time vs Warp calibrations.
- No 2000–3000 episode Pilot; no 5-seed official 20k episode training.
- No silent PHY capture patch. An optional alternate variant requires a new scenario identifier, validation and ablation.
- No ability to guarantee zero remaining bugs beyond tested scope.

Read V163_MACHINE_VERIFICATION.json and V163_EXECUTABLE_ORIGINAL_UAVNETSIM_PACKET_EVENT_AUDIT_VI.md for exact source provenance, raw log paths, failures and recommendations.
