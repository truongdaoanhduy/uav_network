# V302 — Adopt source-grounded UavNetSim networking contracts without deleting DS reliability
Date: 2026-12-07 (Asia/Ho_Chi_Minh).
Branch: experiment/v302-uavnetsim-ack-admission-20261207.
Base V300: b15167e (separate branch; no V300 history rewrite).
Original pinned source: third_party/UavNetSim commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed.
Authors' source: https://github.com/Zihao-Felix-Zhou/UavNetSim
Scope: one behavioral source-aligned correction + opt-in framing/K/Q experiments + CPU Warp regression; NOT full UavNetSim parity.

## A. Implemented: UavNetSim relay queue-full → no hop ACK
Upstream direct evidence: routing/greedy/greedy.py:153-179 and routing/dsdv/dsdv.py:211-237.
They check max forwarding queue size before enqueue and only send hop ACK after admission.
V300 original _finish_tx_v67 scheduled ST_SIFS ACK at events_v67.py:187-196 before _qpush_v67 at :224;
a forced queue-full Warp CPU test established sender would wait for and eventually accept an ACK while relay had not stored the DATA. RED test test_v302_relay_admission_ack.py caught ST_SIFS while receiver queue was full.
V302: events_v67.py checks if DATA's final destination differs from next-hop receiver and that relay's q_count >= q_cap; in that case it does not schedule ACK. Sender retains active DATA until a MAC retry, drop or expiry. Test confirms queue full=no ACK, room=enqueue+ACK, queue drains=next forced transmission accepted.
This is a UavNetSim network-layer modeling rule, NOT a general IEEE 802.11 link-layer ACK/custody guarantee. Other failure causes (TTL-expired, hop-limit, duplicated frames, inconsistent q_used state) are not claimed identical to upstream. Requires CUDA test before production adoption.

## B. Implemented: source-derived optional DATA frame header
V300 legacy fixed airtime = 280+32K microseconds; no source explains extra 12B above UavNetSim base headers.
Pinned UavNetSim utils/config.py: IP_HEADER_LENGTH=160 bits, MAC_HEADER_LENGTH=112 bits, PHY_HEADER_LENGTH=192 bits;
phy/channel.py: packet_length / BIT_RATE * 1e6; BIT_RATE=2e6 bits/s.
Thus upstream simplified header airtime (160+112+192)/2 = 232us, 8-byte DS evidence entry = 32us.
New runtime opt-in data_frame_profile='uavnetsim_header' gives 232+32K; default 'v300_legacy' still 280+32K.
Implement both in gpu/kernels/events_v67.py (start duration AND frame airtime accounting), select via gpu/runtime_v67.py, gpu/state_v67.py, mission_v79.py. No impact on HELLO or E2E ACK format.
WARNING: UavNetSim upstream uses 1024B DATA by default, while DS data packs 8B per evidence; this option aligns the upstream header assumption, NOT packet workload parity or bit-exact IEEE 802.11 long preamble timing.

## C. Implemented: K 16/32/62 and Q 32/64/127 via runtime/mission parameters
New opt-in runtime parameter k_entries: int 1..62; mission packet_entries_per_frame: int 1..62 (default 62).
Existing q_cap 1..127 (mission queue_capacity default 64). Buffer shapes, Warp dims and GPU memory preflight now respect K and Q. Scenarios/YAML unchanged; mission params from_yaml(...,packet_entries_per_frame=16,data_frame_profile='uavnetsim_header') can opt in; use scenario queue override when needed.
Actual Warp CPU injection test with 400 dirty records: mule OFF picks generation newest K (K16=>384..399, K32=>368..399, K62=>338..399); mule ON intentionally follows own-origin cell-index priority (K16=>0..15), which may impair AoI and requires its own ablation. No claim that 62 or 64 optimal.
Cannot set K>62 without extending wire layout and kernel bounds; cannot set Q=200 without widening active_slot and associated storage; never choose unbounded memory on 1024 GPU envs.

## D. NOT removed: single E2E pending per destination
Pinned UavNetSim provides MAC ACK, queue, retransmission, and hop semantics, but NOT the exact DS generation ACK watermark or multiple outstanding DS snapshots.
Original V300 pending_seq, pending_word0/word1 has only one slot/destination. Dropping the W=1 guard alone would replace an old unacknowledged snapshot and make late ACK unable to map to correct generation.
Actual CPU Warp test shows same-destination later request leaves pending sequence+snapshot unchanged.
RFC9002 is authoritative for packet-number-indexed outstanding tracking and loss recovery but is QUIC-specific; RFC9171 is authoritative for DTN identity/age but is not the V300 protocol. They are conceptual references, not paste-in libraries.
Before W2/W4, require multi-slot (destination,seq) snapshots, ack-source validation, duplicate and out-of-order ACK tests, evidence selection excluding in-flight versions, timeout/recovery and GPU memory model.
Do not disable E2E ACK/watermark: otherwise source cannot know which evidence GCS acknowledged; without a replacement it either floods redundant evidence or falsely assumes delivery.

## E. What if remove?
- MAC ACK: no per-hop confirmation/retry; hidden loss rises, not an acceptable source-matched baseline.
- Forwarding queue bound: unrealistic unbounded packets and GPU OOM; still needs finite queue, even if q_cap64 removed.
- E2E watermark: cannot safely skip app delivery bookkeeping in a store-carry-forward network.
- W=1 pending GUARD ONLY: late E2E ACK may apply to wrong payload snapshot; don't remove without a proper W>1 table.
- DATA 280us constant: yes, replace with upstream-derived header profile; it changes airtime/PDR and requires fair cross-policy reruns.
- K62: replace fixed value with parameter K but keep finite upper bound and note large packets consume more airtime.

## F. Verification and status
Environment /home/aduy/miniconda3/bin/python: numpy2.2.6, pytest9.1.1, warp1.18.0 CPU. NVIDIA driver not available, so CUDA tests NOT RUN.
RED: test_v302_relay_admission_ack.py forced queue-full initially failed because receiver was ST_SIFS while relay queue did not accept the DATA.
GREEN: scoped final CPU regression: **63 passed, 15 deselected** under explicit -k exclusions, see command:
  PYTHONPATH="$PWD/research/zhang_xue/src:$PWD" /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v302_relay_admission_ack.py tests/test_v302_uavnetsim_header_profile.py tests/test_v302_packet_capacity_profiles.py tests/test_v264_hello_dv_route_and_ack.py tests/test_v269_phy_ds_blackout_pretrain.py tests/test_v297_current_upstream_warp_parity.py tests/test_v298_uavnetsim_a2a_backend.py tests/test_v300_a2a_network_full_audit.py -k 'not cuda and not no_production_kernel_diff_from_frozen_v299_git and not frozen' --maxfail=1
The V300 frozen source-integrity check is expected to fail on a branch that intentionally changes networking; do not delete or falsify this test. This branch must NOT be reported as original frozen V300, and its metrics cannot be compared as if source were unchanged.
GPU event timing, full 1024x1000, learned MATD3/MASAC, multiple seeds, and W2/W4 remain NOT RUN/NOT IMPLEMENTED. Code has same-AI self-review, not independent code reviewer.

## G. Source links
https://github.com/Zihao-Felix-Zhou/UavNetSim
https://www2.nsnam.org/docs/models/html/wifi-design.html
https://www.rfc-editor.org/rfc/rfc9002.html
https://www.rfc-editor.org/rfc/rfc9171.html
https://arxiv.org/abs/1506.08637

## H. Source-first verification receipt
Single-agent 100x-solo-audit critical/network profile invoked in the same repo with a project-specific Python and real invariant tests.
PASS (3 selected gates): git_diff_check, unit_tests relay admission, property/invariant tests K/Q/dirty handling.
Audit JSON: /tmp/v302_100x_audit_final.json (local scratch, may be ephemeral).
This is a scoped deterministic self-audit, not independent review and NOT CUDA validation.
