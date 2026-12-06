# V304 — Source-grounded ACK repair and overlapping building/no-network contract

Date: 2026-12-07. Base V303 audit commit 8905d8a.
Branch: experiment/v304-source-first-network-geometry-20261207.
Review scope: targeted S0/S1/S2, not complete packet parity, not independent peer review.
Code and evidence on local Sandbox only; no GitHub push.

## S2 — User correction: building–blackout overlap is valid (NOT A BUG)

User specifically confirms that a building/obstacle may lie within a no-network zone.
- Keep existing random_scene_v230.py geometry generator unchanged. No non-overlap restriction was committed.
- A target may lie in blackout but must not lie inside any building footprint.
- Blackout can overlap part or all of building or surrounding outdoor space.
- Building is a flight/obstacle and LoS/NLoS propagation object; blackout is an independent radio outage region.
- phy_v67.py:170–180 zeros radio gain if at least one endpoint is inside blackout, even if this zone overlaps a building.
- The current blackout implementation is ENDPOINT-BASED. If both endpoints are outside blackout, line-of-sight crossing the blackout zone alone does not force link gain zero. Disclose this assumption in the paper.
- This is a scenario design choice, not a rule imported from Zhang or UavNetSim.

Evidence: test_v304_geometry_overlap_contract.py runs Warp CPU seed44 16-world scene generator, validates 15 targets/world, geometrical allowed overlap, zero targets in buildings, some targets in blackouts; second test verifies real Warp PHY equals NumPy under an overlapping building/blackout example.

## S0 — Effective configuration manifest, after launcher overrides, before world construction

Files:
- scripts/gpu/effective_manifest_v304.py: SHA256 canonical manifest, full effective world params and ordered CLI overrides; exclusive create prevents silent overwriting.
- scripts/gpu/run_v81_real_rollout.py: adds manifest only for V298 launcher, at point after GPUWorldV80Params.from_yaml with overrides.
- tests/test_v304_effective_manifest.py: verifies peer/data mule effective ON even when YAML says OFF, prevents contradictory duplicate overrides.

V298 confirmed effective flags: peer=true, data_mule=true, data_frame_profile=v300_legacy, K=62, Q=64, actor95D, MATD3 XY2 fixed communication rule. The model does not learn a communication action.
Evidence: real CPU full-flow 2 env x5 vector steps, 2 learner updates, heldout one 10-step episode, V84_ROLLOUT_COMPLETED; persisted effective manifest equals actual world_params and SHA256 stored in result.
This smoke test does NOT establish convergence, success rate or GPU parity.

## S1 — Fix relay forwarding ACK eligibility

Source: pinned third_party/UavNetSim/routing/greedy/greedy.py lines119–179 and DSDV equivalent. UavNetSim enqueues a new relay packet then ACKs; queue-full => no ACK. This is a network-layer admission ACK convention, NOT a claim that every IEEE802.11 MAC ACK guarantees forwarding custody.

Changed: gpu/kernels/events_v67.py _finish_tx_v67, after checking real successful PHY reception:
1. Drop expired application DATA without new custody, retaining the prior link-ACK policy explicitly (needs separate modeling validation).
2. Deliver DATA or E2E ACK at its final destination, then ACK.
3. For relay packet: validate max hops and visited path BEFORE acknowledging.
4. Previously admitted duplicate PID may be ACKed even when queue subsequently becomes full (lost previous ACK).
5. Newly accepted relay packet: copy DS data, register dedup PID and only then schedule ACK.
6. Queue-full, hop-limit or loop reject: no ACK; sender retains active frame for existing retry/deadline logic.

Red tests originally failed for hop-exceeded, loop, and previously admitted duplicate in full queue on V302. Green after patch.
This is not full UavNetSim parity (routing, capture and overlap event timing differ).

## Verification

- Broad CPU suite: 94 passed, 17 deselected in 12.63s.
- Test modules: V304 manifest/ACK/geometry, V302 relay/capacity/framing, V264 HELLO, V269 PHY, V293 scenario, V295 MATD3, V297 parity, V298 launcher/PHY and V300 networking audits.
- Filters deliberately deselect CUDA, frozen-source gate and one old frozen integrity gate; never report them PASS.
- Python compileall and git diff --check executed.
- No NVIDIA CUDA driver on connected Sandbox: NO CUDA or 1024-env GPU full-horizon proof.
- S0/S1/S2 targeted repairs do not establish W2/W4, K/Q optimum, 3+ independent training seeds or successful mission completion.
- Existing unrelated docs/V283_FULLFLOW_MATD3_EVIDENCE directory left untouched.

## Follow-on gates
1. CUDA replay of ACK/queue/hop/loop/duplicate + no Warp overflow.
2. Compare traffic traces against pinned UavNetSim original SimPy Greedy/DSDV.
3. Validate intended overlapping geometry for >=1024 scenes, >=3 seeds without rejecting overlaps.
4. End-to-end delayed and lost E2E ACK, GCS DS idempotence and AoI.
5. W1/2/4, K16/32/62 and Q32/64/127 experiments only after correctness gates.
6. Frozen effective manifest for each MATD3/MASAC full-horizon trained-policy result.

## Scientific sources
- UavNetSim source: https://github.com/Zihao-Felix-Zhou/UavNetSim
- UavNetSim-v1 paper: https://arxiv.org/abs/2507.09852
- Zhang DS cooperative UAV search: https://doi.org/10.1109/TIV.2024.3352581
- Original MATD3: https://arxiv.org/abs/1910.01465
- MATD3 original implementation: https://github.com/JohannesAck/MATD3implementation
- ns-3 Wi-Fi model: https://www2.nsnam.org/docs/models/html/wifi-design.html

## Additional multi-seed scene verification (CPU)
On 2026-12-07 used V303 real-scene audit_geometry(envs=128) three times:
- seed44: 128/128 valid, 492 building–blackout intersections, 128 worlds with overlap, 0 targets in building, 282 target-in-blackout incidences.
- seed45: 128/128 valid, 493 intersections, 128 worlds with overlap, 0 targets in building, 255 target-in-blackout incidences.
- seed46: 128/128 valid, 495 intersections, 128 worlds with overlap, 0 targets in building, 262 target-in-blackout incidences.
- Each of 384 worlds had exactly 15 distinct targets; 0 geometry errors.
This checks that overlap is allowed and that building exclusion works; it does not prove any target-or-blackout intersection fraction is optimal. CUDA 1024 env not run due absent driver and limited free RAM.
