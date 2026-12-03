# V244 — KIỂM TOÁN THỰC NGHIỆM TỪ V242 (2026-12-04)

## Provenance
- Baseline V242: 5902558eed1c87151272628d7704c18224547db3, không sửa nhánh frozen.
- V244 branch: experiment/v244-v242-targeted-corrections-20261204.
- Test host: Vast RTX 3060 Ti 8 GiB, Python /workspace/v241-audit-venv/bin/python, CUDA Warp, source V244.
- Quy trình: code diff → targeted test → broad regression → SELF-REVIEW (không có subagent code độc lập).

## Những sửa đổi đã thực hiện và test
1. V242-NEW-1: retry stale trong _prepare_starts_v93: gọi chọn packet trước rồi mới đọc quyền retry. Test thực tế ST_BACKOFF cả CPU và CUDA: PASS.
2. V242-NEW-2: step_v67_masked có thể preempt retry bằng HELLO. Đồng bộ điều kiện giữ retry với step_v67. Test regression chung có PASS, nhưng chưa tách shared core nên vẫn có rủi ro copy/paste divergence.
3. V242-NEW-3: CPU spawn fallback dùng building_segment_hits static point + 2m margin khớp conservative AABB; regression PASS.
4. V242-NEW-4: không còn silently reshape (M,3) thành (N,2); reject rõ ràng vì runtime PHY hiện chỉ có global blackout_r. (M,2) vẫn PASS. Chưa implement true per-circle radii ở PHY, không ghi là hỗ trợ (M,3).

## Bằng chứng test thật
- Targeted: 16 passed, 1 xfailed, 0 failed.
- Broad: 54 passed, 1 xfailed, 0 failed; 53.46 s.
- Lệnh: PYTHONPATH="$PWD/research/zhang_xue/src" /workspace/v241-audit-venv/bin/python -m pytest -q tests/test_v230_randomized_scenario.py tests/test_v234_rect_obstacles.py tests/test_v235_blackout_metric.py tests/test_v240_final_scene_full_flow.py tests/test_v241_invariants_and_physics.py tests/test_v242_targeted_contracts.py tests/test_v244_targeted_corrections.py
- XFAIL: invalid action vẫn tăng MAC clock; chưa được xử lý. Không tính XFAIL là PASS.
- Log gốc: vast_gpu_real_test_results.txt; đường dẫn Vast /workspace/v244_broad_regression.log và /workspace/v244_targeted_cpu_cuda_test.log.

## Những đề xuất CHƯA xác minh / chưa triển khai
- P1-ACTION: chưa có atomic fail-closed network transaction. Muốn sửa phải mask toàn bộ phát HELLO, queue, MAC, PHY và không tự ý bỏ qua reset warmup.
- P0-SAFETY, P0-PENDING: CPU/GPU parity MDP còn lệch; chưa chứng minh contract tương đương.
- P0-OBS: LiDAR 16 beams và 765D mới là proposal; chưa có ablation no-oracle, tốc độ, chất lượng học, parity hoặc leakage audit.
- 220kJ: hover budget 1000 bước có bằng chứng ở V242, nhưng chốt làm main paper là quyết định MDP/design, chưa tự áp dụng.
- DS mass 0.8: không có validation/calibration thống kê với exact Bayesian; giữ DS unchanged.
- CCA/PLCP/RF 12dB: các hằng số chỉ là surrogate, chưa được hiệu chuẩn thiết bị và paper không xác nhận chúng là duy nhất/chuẩn bắt buộc.
- First visit only target_legal_mask: là thay đổi reward có thể khiến ô an toàn không target không được khám phá; chưa ablate.
- 6/12/20dB: mới có PHY sensitivity, chưa có MARL training fair multi-seed.
- RNG remaining streams / log provenance: chưa xác nhận full independence và final-commit learner retraining.

## Kiểm tra tài liệu chuẩn / paper
- [IEEE 802.11-2024](https://standards.ieee.org/ieee/802.11-2024/10548/): chuẩn MAC/PHY. Không thể chứng minh từ 1 con số CCA -82 dBm là surrogate tương đương chuẩn.
- [NI LabVIEW Communications 802.11 application framework manual](https://docs-be.ni.com/bundle/377555e/raw/resource/enus/377555e.pdf): nêu CCA signal detect -82 dBm, ED -62 dBm trong ví dụ OFDM 20MHz; phân biệt threshold giữa CCA PD/ED và PER/sensitivity. Không suy ngược rằng mọi sensitivity sẽ phải thấp hơn CCA.
- [ITU-R P.1410-6](https://www.itu.int/rec/R-REC-P.1410-6-202308-I/en): propagation statistics; không buộc footprint fixed 600m².
- [ITU-R P.2109-2](https://www.itu.int/rec/R-REC-P.2109-2-202308-I/en): building entry loss, không chuẩn hóa penalty outdoor mỗi building 12dB.
- [Zeng et al. TWC 2019](https://doi.org/10.1109/TWC.2019.2902559): mô hình propulsion, không đặt pin 220kJ cho kịch bản này.
- [Yates et al. JSAC 2021](https://doi.org/10.1109/JSAC.2021.3065072): AoI định nghĩa, không có reward custom chính xác.
- [Zhang & Zhang TWC 2021](https://doi.org/10.1109/TWC.2020.3037916): radio map path planning, không bắt buộc actor có oracle map.

## SELF-REVIEW: giới hạn và rủi ro tồn đọng
- Không có subagent độc lập hoặc second-AI review. Một tác nhân triển khai và tự xem lại diff.
- Không chạy full train/eval 20k, held-out seed 1000 worlds, multi-seed, CUDA Graph replay benchmark.
- Hai copies network event kernel vẫn có thể lệch trong lần refactor sau.
- Phạm vi test chỉ gồm các tệp liệt kê, không phải full test suite.
- Không merge V243 actor-normalization (V157/553D) vào V242 scenario (549D). Không đổi FP32, algorithm, reward, action.

## Ma trận 26 nhận định V242 được mang sang V244
Đây là **trạng thái theo bằng chứng V244**, KHÔNG tự khẳng định đã xác minh lại tất cả 26 vấn đề.

| ID | Phán quyết V242 | Trạng thái ở V244 |
|---|---|---|
| P0-OBS | PARTIALLY_CONFIRMED_NOT_PROVEN | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P0-SAFETY | CONFIRMED_IMPLEMENTATION_MISMATCH | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P0-PENDING | CONFIRMED_DEFAULT_POLICY_DIFFERENCE | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-RETRY | CONFIRMED_FIXED | TARGETED FIX + tests |
| P1-ACTION | CONFIRMED_OPEN | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-RNG | CONFIRMED_FIXED | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-BUILDING-RETRY | CONFIRMED_BOUNDED_SEARCH_RISK | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-EDGE | PARTIALLY_CONFIRMED | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-FIRSTVISIT | CONFIRMED_BY_FORMULA | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-AOI | NOT_A_GENERAL_BUG | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P1-FP | CONFIRMED_DESIGN | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-POCS | TRUE_EXPRESSION_UNPROVEN_BUG | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-ORDER | CONFIRMED_ORDER_DEPENDENCE_NOT_DEADLOCK | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-CORNER | CONFIRMED_CONSERVATIVE_DIFFERENCE | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-PHY-ADAPTER | CONFIRMED_FIXED_LEGACY_ONLY | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-SPAWN | CONFIRMED_FIXED_FALLBACK_ONLY | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-LEGACY | NOT_A_CURRENT_V241_BUG | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-BUDGET | CONFIRMED_FIX_CANDIDATE | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-RF-12DB | REJECTED_AS_STANDARD | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-BLACKOUT | REJECTED_AS_SHADOWING | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-ITU-600 | REFUTED | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-AOI-PAPER | REFUTED_AS_EXACT_FORMULA | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-CCA | NOT_PROVEN | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-DS | CONFIG_ASSUMPTION | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-SAFEDIST | UNPROVEN_AS_VENUE_REQUIREMENT | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
| P2-PLCP | CONFIRMED_SURROGATE | UNCHANGED / NOT RETESTED AS A SEPARATE CLAIM |
