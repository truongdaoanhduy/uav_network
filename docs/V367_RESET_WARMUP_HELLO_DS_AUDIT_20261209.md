# V367 Part 2 — Reset, initial DS ledger, and 600 ms HELLO warmup (2026-12-09)

## Scope

Inspected the active `OneHopWorldV365` construction and `WarpParallelMissionV79._reset_with_device_mask` on the V367 experimental branch. This is a **runtime observation of 2 CPU worlds, seed 44**, not statistical validation over arbitrary seeds, nor a CUDA world parity result. `V364` and the scientific scenario are unchanged.

## Actual end-to-end reset sequence in the active code

1. `reset_world_v67` and `reset_cells_v67` initialize per-world packet/routing/DS network state.
2. For random geometry, `reset_random_scene_v230` creates buildings, blackout regions and UAV spawn coordinates.
3. `_reset_world_v79` creates target truth in valid cells, sets starting UAV positions/velocity, fills battery with `e_max_j`, and resets mission accounting.
4. The runtime refreshes RF channel gain (`_update_phy`), snapshots HELLO offer pose/velocity (`_capture_hello_offers`) and runs `step_v67_masked` for **600,000 microseconds** using the real MAC event machine, not a direct neighbor-distance oracle.
5. `_finalize_reset_v79` sets `mission_epoch_us = net.now` and clears `net.tx_airtime` for all seven radios; observation generation then uses the decoded HELLO/DSDV state.

Active source references: `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` (`_reset_with_device_mask`); `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_reset_obs.py` (`_reset_world_v79`, `_finalize_reset_v79`); `scripts/gpu/network_peer_observation_v347.py` (recipient-ID-ordered peer telemetry from decoded HELLO).

## Live evidence from Clore CPU simulator

Construction: `make_one_hop_world_v365(envs=2, seed=44, enabled=True, idle_power_w=.2, rx_power_w=.25)` with the installed pinned requirements. All values below were inspected immediately after constructor-triggered reset, before the first agent action.

| Measured field | World 0 | World 1 |
| --- | ---: | ---: |
| Radio `now` (microseconds) | 600,000 | 600,000 |
| `mission_epoch_us` (microseconds) | 600,000 | 600,000 |
| Generated control packets, `stats_control_generated_v312` | 14 | 14 |
| Decoded directed peer HELLO edges (self excluded) | 27 | 30 |
| Valid direct peer DSDV entries (self excluded) | 27 | 30 |
| Initial true target cells, private simulator truth | 15 | 15 |
| Initial UAV battery, joules (all six UAVs) | 220,000 | 220,000 |
| Nonzero positive/negative DS ledger count | 0 | 0 |

`ledger_gen` remained `-1` for all entries in both worlds; decoded HELLO did not directly share targets or write positive/negative DS evidence. The 95D Actor observations contained **57** valid peer telemetry flags across 12 UAV observations, matching the directed decoded HELLO count. Initial one-hop recipient actions were SILENT-only because the candidate dirty-destination masks had no evidence to share, not because the actor was given ground-truth pairwise distances.

After reset, `tx_airtime`, `hello_tx_airtime_us`, `hello_extra_energy_j`, `data_extra_energy_j`, and `radio_listen_energy_j` all had zero aggregate values, while battery remained full. Therefore **the observed warmup is not charged against UAV mission battery**. The source explicitly clears TX airtime after warmup. This is a reproducible accounting distinction, not proof that a particular reward equation is wrong.

## Open modeling decision — do not silently change semantics

The pre-mission HELLO warmup provides neighbor/pose telemetry before mission step 1, but it does not consume simulated UAV battery under current accounting. There are two scientifically defensible conventions depending on the question being studied:

- **Pre-mission network initialization:** 600 ms is setup/calibration outside the mission time/energy budget. Report this in the experimental assumptions and keep the current battery reset convention.
- **Mission-budget-inclusive radio operation:** HELLO activity during the initial 600 ms must count toward battery/radio energy, or equivalently neighbor discovery should begin naturally after the mission clock starts. This requires an explicit changed experiment and a parity/evaluation gate; it would alter initial belief/observation distribution and potentially the learned policy.

No production changes to reset, `ds_aoi_eta`, mission reward, or power accounting were made here. The project should not claim that initial HELLO packets were both physically transmitted **and** fully charged to the simulated UAV mission battery.

## Additional checks to perform later

- Paired fixed-seed ablation of **warmup included vs excluded** from the time and battery budgets, with all subsequent network/sensing parameters held constant.
- Selective reset of only a subset of vectorized environments and preservation of `now`, `mission_epoch_us`, queue/HELLO generations and battery in the unaffected environments.
- CPU-vs-GPU packet/DS parity when a GPU event loop becomes compilable. The current CUDA PHY gate alone does not establish this.
