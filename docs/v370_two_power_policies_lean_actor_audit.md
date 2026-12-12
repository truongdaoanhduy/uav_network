# V370 — Two learned-power architectures; remove redundant actor inputs

**Date:** 2026-12-09. V370 is opt-in and separate from V367–V369. All new results below are **short CPU learning pilots** (no Clore GPU was available during this session). The original V367 repository and V368/V369 sources are not overwritten.

## What was actually removed

Architecture **A, minimal DSDV**: **HELLO 90B + Actor 60D**.
- HELLO maintains UavNetSim-inspired DSDV discovery/route table and MAC; no project-specific 20B pose/velocity/timestamp field.
- Actor observes 47D local/obstacles + 3D source mission flags + 2D own previous P_HELLO/P_DATA + 8D recipient-mask, total **60D**.
- Former 35D HELLO peer pose/velocity/presence/age/distance are dropped from the Actor, not filled with constant UNKNOWN padding.
- Neighbor eligibility comes from decoded, unexpired **DSDV direct 1-hop** route plus dirty evidence and mission permission; no oracle location. Does **not** remove DSDV control routing.

Architecture **B, mobility-aware**: **HELLO 110B + Actor 90D**.
- Preserve existing 20B telemetry (x,y,vx,vy,timestamp) for dynamic peer movement and actor coordination.
- Only remove the **five redundant derived distances** (one for each of the other UAVs) from the original 95D observation: each is mathematically derived from dx and dy.
- Actor 90D = 47D local/obstacles + 5 peers × 6D (dx,dy,dvx,dvy,present,age) + 3D mission + 2D own previous power + 8D recipient-mask.
- Keeping 110B, rather than automatically cutting to 98B, avoids silently changing timing/freshness and velocity-estimation semantics. The 98B proposal would require validated local velocity estimation from two successfully decoded HELLOs and a revised packet payload contract.

**Both architectures support two real trainable control options**:

| Mode | Learned continuous heads | Learned categorical head | HELLO emission |
| --- | --- | --- | --- |
| fixed_hello_learn_data | XY2 + P_DATA1; **P_HELLO exactly 0.100W, not an actor head** | SILENT; UAV 1–6; GCS | Still periodic 500ms |
| learned_both | XY2 + P_HELLO1 + P_DATA1; powers 0.025–0.5W | SILENT; UAV 1–6; GCS | Still periodic 500ms; no learnable on/off switch |

The fixed power is held both in simulated PHY and actual replay/target-policy actions. Critic still sees the executed continuous [XY2, P_HELLO, P_DATA] shape (4D) and 8D one-hot recipient; first 2 actor dimensions remain XY circular force projection. P_DATA only affects transmitted DATA frames. MAC/DSDV ACK power remains 0.100W. Do not call this a pure actor-routing system: DSDV maintains the control-plane neighbor/route table, the Actor chooses immediate application DATA receiver, and data may be relayed on a later Actor decision.

## Experiments run on Ubuntu CPU (not full training)

Reproducibility: seeds **44,55,66,77**, each has **4 parallel worlds × 20 timesteps**; 72 MATD3 gradient updates **summed across four seeds** per arm (18 updates/seed); 110B/90D and 90B/60D are independent experiments. CPU Warp world and CPU PyTorch learner. **HELLO is not turned off**; it is sent periodically. The tables aggregate over all four seeds.

| Experiment | Mode | DATA GCS | GCS MAX new-count gain | MAC retries | Radio energy J | Sum reward | Mean configured P_HELLO W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HELLO90 / Actor60 | HELLO fixed | 365 | 4547 | 277 | 388.94 | -20207.72 | 0.100 |
| HELLO90 / Actor60 | HELLO learned | 318 | 4794 | 293 | 390.53 | -12319.77 | 0.262 |
| HELLO110 / Actor90 | HELLO fixed | 187 | 3925 | 253 | 389.59 | -22707.42 | 0.100 |
| HELLO110 / Actor90 | HELLO learned | 308 | 5139 | 325 | 391.55 | -9924.20 | 0.262 |
| HELLO110 / Actor95 reference | HELLO fixed | 221 | 4671 | 255 | 389.56 | -10959.96 | 0.100 |
| HELLO110 / Actor95 reference | HELLO learned | 204 | 4739 | 302 | 391.16 | -8086.13 | 0.25 |

Artifacts:
- reports/v370_hello90_actor60_two_power_modes_4seeds_cpu_20261209.json
- reports/v370_compact90_two_power_modes_4seeds_cpu_20261209.json
- reports/v370_original95_two_power_modes_4seeds_cpu_20261209.json

**Do not conclude which mode is superior from this data.** This is an on-policy-changing (off-policy TD3 learned) exploration pilot with only 20 environment steps and an untrained/early-training policy; the two modes can visit different UAV trajectories and change offered load. This is neither a controlled packet-trace PHY replay nor held-out deterministic policy evaluation. The mean P_HELLO and P_DATA are **Actor-set power values across all UAV steps**, NOT a mean over actual transmitted RF packets; control HELLO packet counter measures **generated**, NOT successful RX. The energy model is simulator radio TX/RX/idle accounting; it does not prove a real UAV battery saving.

What is evident in this pilot: learning HELLO generally increases HELLO setpoint power and radio energy; reward/GCS-gain may improve, but GCS packet deliveries and retries have mixed behavior. The 90D removal does not always improve the result over 95D, even though the removed dimension was redundant. The 60D baseline is the simplest and cheapest in modeled HELLO airtime.

## Commands

Use project Python on this Ubuntu machine:
`/home/aduy/Documents/NCKH/uav_network/.venv/bin/python`.

Run from the V370 repository root:

~~~bash
# HELLO90, Actor60, learn DATA power/recipient, fixed HELLO
python scripts/gpu/train_one_hop_power_v365.py --actor-obs-mode nopeer60 --hello-frame-bytes 90 --power-mode fixed_hello_learn_data --envs 4 --steps 20

# HELLO90, Actor60, learn HELLO+DATA power/recipient
python scripts/gpu/train_one_hop_power_v365.py --actor-obs-mode nopeer60 --hello-frame-bytes 90 --power-mode learned_both --envs 4 --steps 20

# HELLO110, Actor90, fixed HELLO
python scripts/gpu/train_one_hop_power_v365.py --actor-obs-mode compact90 --hello-frame-bytes 110 --power-mode fixed_hello_learn_data --envs 4 --steps 20

# HELLO110, Actor90, learned HELLO
python scripts/gpu/train_one_hop_power_v365.py --actor-obs-mode compact90 --hello-frame-bytes 110 --power-mode learned_both --envs 4 --steps 20

# Compare both power modes on identical seed/scenario parameters
python scripts/gpu/compare_actor_power_v370.py --actor-obs-mode nopeer60 --hello-frame-bytes 90 --seeds 44 55 66 77 --envs 4 --steps 20 --learner-device cpu --output /tmp/v370_nopeer60_again.json
python scripts/gpu/compare_actor_power_v370.py --actor-obs-mode compact90 --hello-frame-bytes 110 --seeds 44 55 66 77 --envs 4 --steps 20 --learner-device cpu --output /tmp/v370_compact90_again.json
~~~

Optional config examples default `enabled=false`:
- `configs/v370_compact_hello90_actor60.json`
- `configs/v370_compact_actor_power.json`

## Risks and evidence boundaries (SELF-REVIEW)

1. **90B not byte-level serialized.** The original UavNetSim uses a fixed HELLO airtime but a dynamic Python DSDV table. Must implement/verify a bounded codec before claiming 32B DSDV payload suffices.
2. **Moving PHY remains unresolved.** In the current opt-in power world the PHY is not refreshed continuously along the 1s movement step in the same way as a live SimPy event model.
3. **Bidirectional link asymmetry:** learned HELLO power changes discovery; DATA power may differ from ACK power (ACK 100mW). Receiving a HELLO does not imply successful DATA and ACK at arbitrary powers.
4. **HELLO/control-plane traffic is not learned on/off:** scheduled broadcasts still occur even when app DATA action is SILENT. Cannot claim communication is fully silence-gated by RL.
5. **Changing Actor state dimension changes network initialization/weight initialization:** six-arm results are not a causal benefit proof. Longer training and holdout tests should report PDR, latency, AoI, new GCS evidence, total radio J, control bytes, and statistical variance.
6. **Training pilot bounded**: 4096 replay transitions memory limit; not 1M replay nor 20k episodes, CPU Warp environment; local machine did not expose CUDA. No claim of GPU networking parity.
7. **DSDV remains in hybrid**: removing DSDV route advertisements is a separate protocol change requiring a neighbor-table substitute and new HELLO codec, not an automatic consequence of choosing next-hop using MATD3.
8. **No peer-telemetry oracle:** HELLO90/Actor60 discards decoded peer slots entirely; if HELLO110/Actor90 is used, peer entries are derived from actually received frame data, not direct peer position truth.

Suggested next experimental decision: treat **HELLO90/Actor60 + fixed HELLO 0.1W** as a simple reproducible engineering baseline and compare the three more complex modes after real training. Retain both power policies as separate, opt-in experiments until held-out convergence is demonstrated.
