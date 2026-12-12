# V391 CPU audit checkpoint: Z3-C04

## Provenance
- Started from local V390 clean HEAD `cf38b498cebecdfef2b0d7ebed662b8770a8c77d` on `audit/v389-v388-deep-cpu-verification`, NOT the public V388 GitHub branch.
- Pinned UavNetSim `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.
- Only CPU, with no GitHub push, GPU, long-horizon training, or external model review counted as successful.
- Original 87-claim audit item Z3-C04 was classified PARTIAL_FIX_V388; V389 triage marked the broad suggestion PROPOSED_PATCH_REJECTED because an evicted packet may have already been forwarded elsewhere. This patch narrows the fix to provably not-transmitted source DATA.

## Root cause & scope
Queue-full application E2E ACK in Neighbor82 evicts a non-active tail DATA, correctly releasing producer pending snapshot and counting `stats_drop` while leaving its positive PDR registry record. During `reset_world_v67`, positive unreceived, unexpired records count as `v313_censored_unreceived_at_reset`. When that original source DATA has **never begun a MAC TX**, it has no legitimate in-flight copy and is a definitive local loss, not a packet censored solely because the episode ended.

**Patch:** `mac_storage_v383.py::_qpush_v67` only for original source-owned GCS DATA, PDR audited cohort enabled and `q_upstream_ttl==0`; look up exact source sequence and original expiry in the bounded 128-slot registry, set only `pdr_expiry_v308` to `s.now[e]`. Offered/admitted/received counters and data TTL unchanged. Failed ACK priority eviction, evictions at relay and original packets with TX attempts remain pending/censored. Note this is an application ACK policy; it is not copied verbatim from UavNetSim's independent MAC hop ACK.

Pinned UavNetSim `simulator/metrics.py` counts generated DATA and delivered unique DATA packet IDs independently (`record_generated`, `snapshot`). The loss remains in the denominator, not silently deleted.

## CPU evidence
- `001_RED.log`: exactly **2 FAILED, 2 PASSED** on original source (unsent eviction miscounted).
- `002_GREEN.log`: exactly **6 PASSED**, including original W3-C01 pending-clear and DIFS/BACKOFF regression.
- `003_full_cpu.log`, `003_full_cpu.xml`, `003_full_cpu_command.json`: inherited V390 broad suite + four new regression tests: **1294 PASSED, 74 SKIPPED, 20 historic SHA DESELECTED; 0 FAILED**, exit 0, **283.66 s**.
- `004_legacy_ci_cpu.log`, `004_legacy_ci_cpu.xml`, `004_legacy_ci_cpu_command.json`: **272 PASSED, 65 SKIPPED; 0 FAILED**, exit 0, **48.20 s**. These are local CPU tests, NOT a new hosted GitHub Actions run.
- `005_neighbor82_smoke.log` / JSON: `envs=1`, `steps=2`, 95D Actor, HELLO82 Neighbor82, `training_updates=0`, `replay_size=2`, `mac_overflow_worlds=0`, exit 0.
- External code reviewer attempts are **NOT VERIFIED**: Codex CLI unsupported model; Claude Code CLI not logged in. Self-review and actual Warp CPU tests are the review evidence.

## What is NOT closed
The remaining 86 V388 87-issue allegation rows have not been individually re-verified **in this V391 checkpoint**; historic V390 evidence may resolve some, but the V391 column does not override it. Original V387 93-claim matrix is a different historical classification; do not sum both sets as unique bugs. One patch is not complete networking UavNetSim parity. CPU PASS does not verify CUDA, trajectory quality, scientific reward design or 20k episodes. Future fixes must still follow serial RED -> root cause -> patch -> GREEN -> full CPU before GPU.
