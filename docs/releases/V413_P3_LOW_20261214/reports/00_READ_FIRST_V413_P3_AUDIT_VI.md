# V413 P3_LOW — Đối chiếu 25 mục kiểm toán gốc
Cơ sở V412 SAFE, V410 P3 master + Fix A/B nguyên văn; không tự động tin kế hoạch sửa.
Tổng: 16 FIXED V413, 2 inherited FIXED V412, 3 PARTIAL, 3 OPEN, 1 AS_DESIGNED.
V413 chỉ tập trung P3. Không khẳng định P1/P2 cũ đã xong, RL đã hội tụ hoặc UavNetSim full-trace parity.

| Mã | Active V410 | Trạng thái V413 | Root cause/action |
|---|---|---|---|
| V410-D1-08 | CONDITIONAL | PARTIAL | 3 masked copy=True clones avoided; full-batch Torch pack still runs. Duplicate of D5-08. |
| V410-D1-09 | CONDITIONAL | FIXED | Neighbor82 0.1W power cap validated before world allocation. |
| V410-D1-10 | CONDITIONAL | FIXED | C3 diagnostic local oracle matches reward gate. |
| V410-D1-11 | YES | FIXED | Removed duplicate 3RF shape/device validation. |
| V410-D2-05 | CONDITIONAL | OPEN | Kahan zombie requires propagating battery compensation into motion, radio and obstacle kernels; preflight default guards only its own flow. OPEN. |
| V410-D2-06 | YES | FIXED | Reject positive TX airtime with zero TX union in both validation/debit; legalize three old test fixtures. |
| V410-D2-07 | NO | FIXED | Legacy ACK attribution follows current per-env tx_power_current, not static config. |
| V410-D2-08 | NO | PARTIAL | Fixed 2 brittle bare test imports, left deprecated unused helpers to preserve historical API. |
| V410-D3-05 | CONDITIONAL | FIXED_INHERITED_V412 | Inherited V412 reset GCS cache/flag fixes. |
| V410-D3-06 | NO | FIXED | RadioListenWorldV345 allocates V407 TP snapshot/cache for C3 reward. |
| V410-D3-07 | CONDITIONAL | FIXED | TP unlatch clears frozen and REBASES min uncertainty, not just clear frozen as audit Fix A. |
| V410-D3-08 | NO | FIXED | Nonfinite DS p/n return vacuous mass in FP32 and FP64 paths. |
| V410-D4-07 | NO | FIXED_INHERITED_V412 | Inherited V412 radio scratch clear on overflow. |
| V410-D4-08 | YES | AS_DESIGNED | Blackout awake radio pays documented idle 0.2W; changing it alters RL energy contract, AS DESIGNED. |
| V410-D4-09 | YES | FIXED | Midflight TTL expiry excludes current not-ACK-eligible transmission from pending grace. |
| V410-D4-10 | YES | FIXED | Final ST_WAIT_ACK blackout drop adds exhausted retry counter. |
| V410-D4-11 | YES | OPEN | Redundant route2 rx_lock writes and legacy no late capture: require independent trace parity; OPEN. |
| V410-D4-12 | YES | FIXED | Owner PID cleared with backoff counter in 3 ACK/drop paths. |
| V410-D4-13 | CONDITIONAL | FIXED | CCA invalid channel fails closed in main and ACK sidecar, CPU and CUDA smoke. |
| V410-D4-14 | NO | FIXED | V395 12-argument kernel restored for legacy; timed 13-argument V413 production kernel. |
| V410-D5-05 | YES | OPEN | 5 production modules remain over 500LOC; requires dedicated refactoring with checkpoint ABI tests. OPEN. |
| V410-D5-06 | CONDITIONAL | FIXED | 13 sequential D2H counter arrays batched into 1 Torch stack .cpu().numpy in Warp reader; exact CPU metric JSON unchanged. |
| V410-D5-07 | NO | FIXED | fast_train_eval_2xt4 supports Xue 92D observation schema. |
| V410-D5-08 | YES | PARTIAL | 3 masked refresh full batch clones eliminated; full Torch packing remains. PARTIAL. |
| V410-D5-09 | CONDITIONAL | FIXED | Compensated radius squared and coordinate squares via Dekker for fractional radii. |

## Tệp nguồn và bằng chứng
Bảng đủ 25 lỗi và nguyên nhân nguyên văn: reports/V413_ALL_25_P3_VERDICTS.json.
Toàn bộ nguyên bản V410 và hai Fix A/B: reports/V410_P3_LOW_25_ORIGINAL_AND_PHASE3_AB.json.
Log RED->GREEN / CPU / CUDA trong evidence_cpu và evidence_cuda, rejected trials trong rejected_trials.
Patches so sánh V412 -> V413 và V410 -> V413, full source gồm third_party/UavNetSim trong source/.
Chỉ những lỗi có test đã chạy thực mới ghi FIXED.
