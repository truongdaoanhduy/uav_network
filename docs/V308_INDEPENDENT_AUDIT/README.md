# V308 independent audit - FULL source ZIP (2026-12-07)

Base: truongdaoanhduy/uav_network HEAD 3ebd6d5ec83f217955e5d528427d3f063975afc4; UavNetSim c2703f24eb58cdb557a5f67ded5c7b0368a964ed. Contains uncommitted V306/V307/V308 opt-in patches; no GitHub push or checkpoint.

## Verified and caveats

- P0-1: per-source offer_index, R=128, opt-in FALSE default. 11 CPU PASS, 7 GPU PDR PASS, 21 GPU selected regression PASS. Ring fails closed above 128 simultaneously live offers per source; W4 x10Hz x10s implies 400, so do not claim universally alias-free.
- P0-2: UavNetSim SimPy vs Warp packet-event S1-S6 scoped harness 21 PASS after correcting erroneous S2 first-attempt vs retry check and S3 arbitrary exact-two ACK expectation. This does NOT prove total MAC/PHY equivalence.
- P1-2: CPU hop-admission ACK opt-in, default FALSE; 5 CPU PASS and 4 CPU/CUDA integrated parity PASS. UavNetSim routing-hop custody semantic, NOT a general IEEE 802.11 MAC normative requirement.
- PDR extra memory: 6,172 B/env = 12.0546875 MiB at 2048 envs because legacy buffer is kept. The ZIP proposal +5,640B/env assumed replacing legacy instead.
- CUDA fullflow: W2 and W4 each 1024 env x2 steps, integrated PASS, V307/308 flags ON, no learning updates. No evidence of long-run PDR or convergence.
- Candidate A5 15m/s, 5m/s² supported YAML loads and real mission steps CPU+Vast PASS; NOT frozen and canonical V298 launcher hardlocks exact original YAML and speed50 accel10.
- User-proposed V308 frozen YAML DOES NOT LOAD: 29 unknown fields including reward mode, mobility substeps, 2sec E2E pending timeout, HELLO jitter, metadata schema_version.
- HELLO is functional routing control and peer pose observation. Blackout-building overlap legal; targets can lie in blackout but not in building. Unified A2G A2A is modeling assumption.
- Torch2.15.0+cu132 / Warp1.18 GPU pointer-sharing and bidirectional write preflight PASS, pip check PASS on Vast. Not proof that original pinned Torch2.7.1+cu118 works the same.
- CURATED CPU 85 PASSED 32 DESELECTED. No complete-repo exhaustive test, no 20K training, no multi-seed convergence.

## Blocked pending scientific proof
P0-1 full episode PDR trace; P0-2 independent event timeline beyond fixtures; P0-3 local vs GCS reward ablation; 2-second E2E source release; HELLO clock jitter/pose extrapolation; movement-phy substeps; A2G sensitivity and exact YAML SSOT; pilot >=2K episodes multiple seeds.

## Files
FULL_SOURCE/: source code and pinned UavNetSim file copy, includes V306 V307 V308 changes.
PATCHES/: cumulative git diff against V305 HEAD; source already patched, so do not apply it twice.
ORIGINAL_6_REPORTS/: exact as-uploaded V308 docs.
EVIDENCE/: actual Vast job logs and JSON for W2, W4.
README and PACKAGING_MANIFEST.json: review summary and hashes.
