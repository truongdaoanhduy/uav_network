# V378 Stage 1: V377 effective configuration, without modifying scientific behavior

The V377 source is frozen at commit `6163ba6f`. This change is isolated in
`fix/v378-v377-effective-config-manifest-20261210`. It does **not** modify the
frozen `production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml`, PHY/MAC,
Actor, DS fusion, motion, reward, or source UavNetSim constants.

## Problem and practical impact

The source YAML contains `enable_peer_dissemination: false`,
`enable_data_mule_forwarding: false` and `ds_fusion_mode: sum`. The active V377
one-hop runtime explicitly opts into `enable_peer=True`, `enable_data_mule=True`
and `zhang_max_fusion_v364=True`. This is intentional:

- `enable_peer` enables DS sharing between UAVs;
- `enable_data_mule` enables relaying DS that originated from *another* UAV;
- `zhang_max_fusion_v364` applies per-original-source MAX count fusion to
  prevent source replicas from artificially increasing GCS belief.

**Do not delete** these overrides or edit the immutable V336 YAML to match.
Those changes would silently alter the training MDP and break parity with
previous runs. The actual defect is unrecoverable run provenance and misleading
output text that calls Neighbor82 DSDV.

## Fix

Every `run_one_hop_cpu_v365` result now embeds `effective_config` derived from
the *instantiated* World and network dimensions (92 runtime world parameters,
input profile and source YAML SHA256, exact shadowed fields, semantic protocol
label, AoI-decay-active and moving-PHY-active flags). CLI calls supplying
`--output output.json` also write `output.effective.json` automatically.
`result['semantics']` uses the correct Neighbor82 label in that mode.

Example:

```bash
P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python
$P scripts/gpu/train_one_hop_power_v365.py \
 --envs 2 --steps 8 --seed 44 --batch 4 --learning-starts 2 \
 --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 \
 --power-mode learned_both --max-learned-power-w 0.1 \
 --ack-power-w 0.1 --gcs-hello-power-w 0.1 \
 --max-events-per-step 16384 --output /tmp/v378_config_example.json
```

Read `/tmp/v378_config_example.effective.json` for the true configuration.

## Remaining scoped issues, NOT silently fixed here

1. **AoI**: current `ds_aoi_eta=0`, `static_raw_count=True`, so Xue's
   freshness-weighted DS fusion is not active. This is a scientific design
   choice for stationary targets, not proof that messages don't have delays.
   Test AoI-decay as an independently identified ablation, only after deciding
   its meaning for static-target positive/negative evidence and age tracking.
2. **Neighbor82**: this is the required Actor-selected per-hop protocol. It
   deliberately doesn't advertise full DSDV routes. A historical `routing_profile`
   string remains `dsdv` because it selects shared MAC/ACK plumbing; do not
   rip out associated memory/kernels without tests demonstrating they are dead.
3. **PHY**: channel gain remains fixed across the 1s MAC window. The separate
   V330 moving PHY extension is explicitly incompatible with V377 two-power
   world today. It needs a controlled integration and PHY/MAC parity tests;
   simply changing the flag will raise.
4. **UavNetSim pinned submodule**: pin is present, local checkout missing;
   generated source constants permit runtime but do not prove bit-perfect source
   parity. Restoring submodule is a provenance/verification task, not a runtime
   protocol modification.

## Verification

- Targeted regression: 84 passed (tests V375-V378).
- Short 2env x 8step same-seed comparison against committed V377: all
  previously exported *numeric and other unchanged* fields match. Only the
  corrective protocol semantics text and new effective manifest differ.
- CPU only; not full 20k episode convergence, no CUDA parity claim.
