# V395 CPU-first Audit Repair Implementation Plan

> **For agentic workers:** Use systematic debugging, failing real-CPU regressions, a minimal patch per cause, and verification before claiming a fix.

**Goal:** Verify every submitted audit claim against V395 ba22e59, repair correctness defects without changing the scientific baseline silently, and hand over a fully runnable source archive with evidence.

**Architecture:** Preserve canonical MATD3/MASAC and Warp CPU World, locked 91D/5D action ABI, 6 UAV Neighbor82 and 3 learned 25-100 mW powers. Isolate code on this worktree and keep the original pristine; fix failing behavior at its origin with end-to-end tests. Defer changes that redefine model/reward/PHY until a controlled A/B design and baseline parity exists.

**Tech Stack:** Python 3, NVIDIA Warp 1.18, PyTorch 2.7.1 FP32, pytest 9.1, pinned UavNetSim c2703f24.

**Spec:** user-provided V395 72-issue audit plus active handoff prompt.

## Global Constraints
- HEAD parent ba22e593abfbf9821498954cce5c037e1492775c.
- Only canonical MATD3/MASAC; 6 UAV, GCS id 6, 91D obs/5D continuous/8 discrete.
- HELLO/DATA/ACK independently learned P in [0.025,0.100] W; GCS ACK .100 W.
- ds_aoi_eta=0.0, static_evidence_mode=raw_u16_count, no AoI freshness reward added.
- Real CPU red/green + broad regression before CUDA Clore; document GPU unavailable explicitly.
- Preserve choice points vs true defects and do not silently change reward function, PHY propagation model, checkpoints or MDP.

## Review Focus
- Endpoint vs swept collision: do not redefine paper physics silently.
- Battery retired writeoff vs energy used: separately account exact physical joules.
- RX decoded duration below CCA: decoder success is not CCA-busy.
- Seed reset vs selective reset: preserve independent episode progression.
- One-hop network vs legacy DSDV relays: do not break legacy mode 2.

## Tasks
- [ ] T1: D-01 fail baseline existing in-flight DSDV test; guard Neighbor82 one-hop RX path; test GREEN + legacy DSDV controls.
- [ ] T2: D-03 controlled HELLO timestamp RED; set decoded RX-end timestamp; test GREEN + peer age monotonicity.
- [ ] T3: E-02 reproducible seed reset RED; reset actual world unconditionally; deterministic reseed full worlds; test GREEN.
- [ ] T4: E-04/E-05/E-11 information telemetry RED; separate OOB, collision-risk, physical energy, writeoff and post-step alive; test GREEN.
- [ ] T5: C-04 decoded RX airtime RED; decouple CCA busy from successfully decoded frame; test GREEN with CPU RF PHY.
- [ ] T6: E-07 stream scope + E-08 minimal observation calls; verify CPU regression, only claim CUDA after Clore.
- [ ] T7: remaining P0/P1 risks: independently reproduce, isolate model choices vs defects, fix only verified causes with tests, record open issues precisely.
- [ ] T8: canonical MATD3/MASAC 2-env CPU smoke and broad pytest; package full source, submodule, diff, audit matrix and test logs to Downloads. Check SHA256.
