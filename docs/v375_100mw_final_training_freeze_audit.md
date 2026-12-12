# V375 — Chốt toàn bộ RF 0,1 W cho training MATD3

Date: 2026-12-10. Source branch experiment/v375-rf100-learning-freeze-20261210 (parent V374 0034daf).

## Cấu hình hiệu lực

| Thành phần | Giá trị |
|---|---|
| HELLO UAV | fixed 0,1 W hoặc learned 0,025–0,1 W |
| DATA UAV | fixed 0,1 W hoặc learned 0,025–0,1 W |
| DSDV direct ACK | fixed 0,1 W |
| Application E2E ACK | fixed 0,1 W |
| GCS HELLO | fixed 0,1 W |
| Actor action | XY2 + trainable HELLO0/1 + DATA0/1 + 8-way recipient |
| One-hop selection | DSDV local received route mask, no oracle range |
| Pilot replay | 4096 transitions; not 500k/1M long-run |

Defaults of HybridMATD3V344 and run_one_hop_cpu_v365, plus --max-learned-power-w CLI, changed from 0,5 W to 0,1 W. Source radio physical normalization P_MAX=0,5W remains to retain the previously frozen critic/action ABI; actual learned maximum equals 0,1 W (new explicit output field effective_hello_data_power_ceiling_w). Older V344/V345/V368/V369/V370 training/ablation entrypoints explicitly pass 0,5 W to preserve historical behavior only if called intentionally. V375 strictly uses 0,1 W.

## Actual 4-seed pilot ×3 modes ×2 HELLO profiles

Each mode per profile: 4 seeds 44/55/66/77 ×4 envs ×40 steps, 152 gradient updates across all seeds. CPU Warp PHY/MAC with MATD3 CPU learner. Different actor modes produce different trajectories/traffic; no causal interpretation of GCS packet counts.

| HELLO / Actor | Policy | Mean HELLO W | Mean DATA W | GCS DATA | Peer DATA | GCS MAX gain | Retry | Reward | Battery J |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 90B / 60D | HELLO+DATA cố định | 0.100000 | 0.100000 | 372 | 1807 | 8232 | 944 | -7290.28 | 1510165.92 |
| 90B / 60D | HELLO cố định, DATA học | 0.100000 | 0.063338 | 590 | 1442 | 7571 | 1086 | -9483.64 | 1567489.84 |
| 90B / 60D | HELLO+DATA đều học | 0.062546 | 0.062651 | 599 | 1818 | 9049 | 1306 | -5058.14 | 1522060.73 |
| 110B / 90D | HELLO+DATA cố định | 0.100000 | 0.100000 | 367 | 1921 | 9710 | 1219 | 26500.16 | 1570200.20 |
| 110B / 90D | HELLO cố định, DATA học | 0.100000 | 0.062176 | 399 | 1826 | 7635 | 1054 | -10693.87 | 1629543.17 |
| 110B / 90D | HELLO+DATA đều học | 0.062432 | 0.062447 | 574 | 1908 | 9278 | 1515 | 1920.58 | 1585809.36 |

Learned actual power means are ~0,062–0,063 W (not forced at 0,1 W). Tanh saturation = 0% in all trainable power/motion heads at each seed's final delayed-actor update in these short pilots. This does not guarantee long-run stability.

## 128-env integration smoke, 5 steps / seed44

| Check | Observed |
|---|---:|
| envs, steps | 128, 5 |
| Replay transitions | 640 |
| MATD3 update calls | 4 |
| GCS DATA / peer DATA | 899 / 1696 |
| Peak HELLO W | 0.099981792 |
| Peak DATA W | 0.099902116 |
| ACK/GCS HELLO W | 0.1 / 0.1 |
| MAC overflow | 0 |
| Last actor loss | -0.205184 |
| Last critic loss | 102968.605469 |
| Last tanh saturations motion/HELLO/DATA | 0.0 / 0.0 / 0.0 |

## Independent compatibility checks

V375 vs frozen V373 exact three-mode baseline (cap0,1; ACK0,1; GCS HELLO0,1):
- 90B60D: 84 numeric values, maximum absolute deviation 0; PASS
- 110B90D: 84 numeric values, maximum absolute deviation 0; PASS

168 parity checks total. Targeted broad regression 163 PASS, 7 SKIP (CUDA-dependent). 100x SOLO selected training gates 3 PASS. Self-review, not independent reviewer.

## Caveats / unfinished

- Clore MCP unavailable (connection failed), and connected Ubuntu has no accessible NVIDIA driver. CUDA learner and CUDA network parity were NOT tested this turn.
- No 20k episodes; code currently bounded by 1000 vector steps/call, replay 4096. Long training on 1024 worlds/replay500k-1M needs separate verified runner/resources.
- UavNetSim 90B DSDV HELLO serialized routing table not byte-accurate proven; 110B adds peer20B telemetry and changes actor available info.
- PHY recomputed per 1-second world step, not proven continuous-event SimPy UavNetSim parity. Hop ACK sidecars and app E2E ACK remain project-specific limitations.
- Long training tanh saturation may differ despite 0% here. Short pilot does not identify best policy.
- Existing frozen archives/source V374 remain separate. No GitHub/Clore sync claimed.

## Reproduce

From /home/aduy/Downloads/UAV_NETWORK_V375_FINAL_RF100_LEARN_20261210 with P=/home/aduy/Documents/NCKH/uav_network/.venv/bin/python:

1) $P scripts/gpu/compare_rf100_learner_v375.py --seeds 44 55 66 77 --envs 4 --steps 40 --batch-size 8 --hello-frame-bytes 90 --actor-obs-mode nopeer60 --output /tmp/v375_90_repeat.json
2) $P scripts/gpu/compare_rf100_learner_v375.py --seeds 44 55 66 77 --envs 4 --steps 40 --batch-size 8 --hello-frame-bytes 110 --actor-obs-mode compact90 --output /tmp/v375_110_repeat.json
3) $P scripts/gpu/train_one_hop_power_v365.py --envs 128 --steps 5 --batch 64 --learning-starts 1 --power-mode learned_both --hello-frame-bytes 90 --actor-obs-mode nopeer60 --output /tmp/v375_128_repeat.json

Evidence: reports/v375_RF100_90B60D_4seeds_40steps.json; reports/v375_RF100_110B90D_4seeds_40steps.json; reports/v375_RF100_128env_5steps_smoke.json; reports/v375_100mw_v373_baseline_parity.json; reports/v375_100x_solo_audit.json.
