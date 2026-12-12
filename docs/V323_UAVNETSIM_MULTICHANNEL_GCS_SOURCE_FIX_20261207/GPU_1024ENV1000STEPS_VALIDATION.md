# V323 MATD3 rollout status — 1024 worlds × 1000 vector steps

Recorded directly from Vast RTX3060 job `df9891bd1c37` on 2026-12-07 UTC.

| Metric | Observed value |
|---|---:|
| World envs | 1,024 |
| Vector steps | 1,000 |
| Transitions / replay rows | 1,024,000 |
| MATD3 updates | 3,988 |
| Replay allocation | 1,349,566,464 bytes |
| Overflow checks | 1,000 / 1,000 steps, no overflow |
| Episodes ended | 5,120 |
| Episodes requested by original launch | 20,000 |
| Original launch status | FAIL: `Episode goal not reached within the maximum vector steps` |
| GCS radio antenna | z = 1.5 m |
| Packet channels | 1, 6, 11 |
| Scientific convergence | **not demonstrated** |
| GPU used (observed) | 2,958 MiB RTX3060 |
| Stack/thread (compiled SM86) | 1,280 bytes |

**Interpretation**: The source-network integration ran for every requested vector step without overflow. The result is **not a successful 20K-episode training run**. The early V323 runner applied `target_episodes=20,000` even in the fixed-step validation; this was subsequently corrected. Default V323 fixed-step mode now uses `--target-episodes 0`, while `--full-training` retains 20K. This change was dry-run checked for both targets; the corrected 1024×1000 command was not re-executed on GPU.

**Source**: original execution result `/tmp/V323_MATD3_SOURCE_MULTIACK_1024ENV1000STEPS.json` and progress JSONL on the Vast instance. This report is a transcription of inspected fields, not the full training output.
