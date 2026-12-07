# V323 — UavNetSim source-based 802.11b multi-channel + concurrent PHY ACK + fixed GCS antenna

**Date:** 2026-12-07. **Repository:** `truongdaoanhduy/uav_network`. **Reference:** `Zihao-Felix-Zhou/UavNetSim`, pinned commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. **Code:** isolated V323 candidate, copied from V320; no GitHub push and no mutation of upstream code.

## Main fixes

1. **Original channel assignment** from `allocation/channel_assignment.py`: each new DATA and DSDV periodic/immediate/forwarded HELLO packet selects channel from **1, 6, 11**. Data relays and retransmissions retain the original packet channel. MAC/PHY ACK inherit DATA channel. Random choices use an independent GPU SplitMix64 stream and are **not bit-exact** with Python `random.Random(node_id+seed+66)`; source choices and distribution are preserved.
2. **Channel-aware CCA/SINR**: per-frame source `Channel._channel_overlaps` condition `abs(channelA-channelB)<5`, CCA threshold **−82 dBm**, packet success SINR threshold **6 dB**. PHY interference accounts for overlap duration and all concurrent transmitting frames; original `Channel._evaluate` and `Channel.is_busy_for` serve as independent CPU oracles.
3. **Concurrent source PHY ACK sidecars**: UavNetSim DSDV calls `Phy.unicast` independently after SIFS, so multiple ACK frames from one receiver are possible, even while that node is transmitting MAC DATA. Earlier V320 only stored one, causing reproducible **50/64 simulated worlds** to fail at step2 when channel 1/6/11 improved decodability. V323 provides **8 independent direct PHY ACK records/radio**, with own due/end, receiver, PID, channel and accumulated interference energy. If more than8 coexist, fail closed with overflow reason code4, never silently drop.
4. **Warp CUDA stack OOM fix**: no new `wp.array` fields in `NetworkBuffersV67`: source channels and RNG packed into extra planes of existing `q_expiry`, `dsdv_ctrl_ids`, `dsdv_purge_due` and `hello_rng`. SimDims adds scalar `source_multichannel`. 319,408 byte/thread initial V323 stack fell to 864 bytes after packing; multi-ACK source kernel ~1,232 bytes; aggregation-optimized kernel ~1,280 bytes/thread on RTX3060 SM86.
5. **GCS RF antenna**: GCS logic remains `(0,0,0)` at radio index6; radio-only XYZ sets GCS antenna z=1.5m in the V323 runner. Source `Channel`/A2A gain and DSDV apply to this stationary endpoint. **There is no GroundStation class in original UavNetSim**; the fixed station is mission extension, 1.5m not upstream default. Do not confuse antenna z with UAV altitude50m or GCS logical position. Selected source A2A+DSDV are valid original modules but not upstream simulator defaults (`CHANNEL_MODE='online'`, `ROUTING_PROTOCOL='Greedy'`).
6. **LoS/terrain**: kept the existing 10 axis-aligned rectangles (roof110m), 3 blackout zones, flat terrain absent. Original `Airspace` rectangles are a subset of Shapely polygons; 1024 random GPU source-vs-Warp rectangle LoS tests passed at max relative gain error 2.74e−7. The optional terrain mesh **is not part of this flat mission**. Source `Airspace` with terrain and a GCS antenna at z0 can create asymmetric false NLoS due to endpoint collision: separate antenna coordinate avoids that edge if terrain is later enabled.
7. **A2A cache**: original UavNetSim caches path gain on-demand, refreshing after ≥100ms or displacement≥1m; V323 keeps the radio XYZ fixed for every 1-second MAC/PHY window, then refreshes after movement. With fixed within-window geometry, repeated source refreshes yield unchanged gain. If motion is integrated inside MAC windows later, port exact on-demand cache rather than assuming 1-second equivalence.
8. **Reference protection**: expanded 10 to **18 watched upstream source files**; source generator `--check` and checksum guard require exact original commit and valid AST of ChannelAssigner's channel choices/overlap. Other source radio scalars **30/30** matched in V314 audit.

## Verification (accurate scope)

- Original UavNetSim PHY `Channel._evaluate` + CCA `Channel.is_busy_for`: **18/18 CPU+CUDA differential cases PASS** (nine ordered 1/6/11 channel pairs × two backends).
- Channel ownership/lifecycle: **2/2 CPU+CUDA PASS**.
- Separate GCS radio antenna at z0/z1.5/z2, original A2A gain, GCS logical stays z0: **7/7 CPU+CUDA PASS**.
- Two independent direct PHY ACK frames from same node simultaneously with DATA; original `Channel._evaluate`: **2/2 CPU+CUDA PASS**.
- Legacy single-sidecar source PHY tests unchanged: **2/2 CPU+CUDA PASS**.
- Sandbox Ubuntu regression suite: **50 PASS, 19 SKIP** (SKIP means no CUDA driver); original source WATCHED18 and numeric30 PASS.
- 64 env ×5-step MATD3 GPU smoke (GCS antenna1.5, 1/6/11, 8 ACK slots): `V84_ROLLOUT_COMPLETED`, `integration_pass=true`, 320 replay transitions, 4 MATD3 updates, no overflow through five checked steps.
- **1024 env ×1000-step GPU MATD3 was executed**: 1,024,000 replay transitions, 3,988 MATD3 updates, overflow checked at all 1000 vector steps (no overflow), 5,120 completed episodes. The original launch finished with status `FAIL` **only because it still required 20,000 episodes**; this is a scientifically unmet training target, NOT a networking failure. The V323 runner now separates capped rollout (`--target-episodes 0`) from `--full-training` (`--target-episodes 20000`). RTX3060 GPU use observed around 2958 MiB. Scientific convergence remains unproven.

## Launch

From a checkout that has restored the exact original UavNetSim Git clone at `third_party/UavNetSim`:

```bash
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/generate_v311_uavnetsim_source.py --check

# V323 is a distinct experiment identity; it NEVER uses --canonical-v313.
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/train_fullflow_v323.py \
  --smoke --output /tmp/v323_smoke.json

PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/train_fullflow_v323.py \
  --steps 1000 --output /tmp/v323_1024env_1000steps.json

# Request the full 20K-episode convergence target rather than a 1000-step integration cap:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/train_fullflow_v323.py \
  --full-training --steps 20000 --output /tmp/v323_full20k.json

# Explicit non-default antenna ablation:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" python scripts/gpu/train_fullflow_v323.py \
  --gcs-antenna-height-m 0.0 --smoke --output /tmp/v323_gcs_z0_smoke.json
```

V323 uses frozen V313 source scenario and MATD3 learner recipe but keeps a distinct experiment identity; `train_fullflow.py` itself is not modified.

## Restoring the pinned UavNetSim original source from the full ZIP

A ZIP can contain all original source text but deliberately omits nested `.git`. The source checksum command depends on a **Git checkout at the exact pin**. To reconstruct after extraction:

```bash
mv third_party/UavNetSim third_party/UavNetSim_SOURCE_FILES
git clone https://github.com/Zihao-Felix-Zhou/UavNetSim.git third_party/UavNetSim
git -C third_party/UavNetSim checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
python scripts/gpu/generate_v311_uavnetsim_source.py --check
```

Keep original UavNetSim `LICENSE` (MIT) and authors' notice with any distributed copies.

## Remaining differences / scientific limitations

- Exact Python Mersenne-Twister random sequence, SimPy same-timestamp scheduling tie order, dynamic/unbounded packet/waiting lists, source-control HELLO/DS mission payload extensions, original `CHANNEL_MODE='online'` RT and `Greedy` defaults are **not fully identical**. V323 is a source-anchored **A2A + DSDV option port** with mission extensions, not the entire original simulator.
- Eight ACK sidecars/radio, DSDV control FIFO32, exact seen IDs hash1024, retry hash512 are bounded GPU state; overflow must remain an invalid result. These bounds are absent or different in Python source.
- GCS A2A for ground node is a baseline modeling extension, **not** a validated 2.4GHz A2G channel or the original UavNetSim GCS code (which doesn't exist). To study A2G specifically, add external measured model under an explicit ablation, do not silently replace source path gain.
- MATD3 convergence and all-target scientific mission success are unproven; Kaggle T4×2 not tested. Baseline energy, reward and RL semantics are not changed by this networking candidate.
- GitHub main and original source intentionally left unchanged; user Ubuntu Sandbox ZIP is the deliverable.
