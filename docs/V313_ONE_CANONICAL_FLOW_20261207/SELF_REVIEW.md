# V313 SELF-REVIEW — kiểm chứng theo rủi ro

Đây là tự kiểm tra bởi chính AI đã viết mã, KHÔNG phải một reviewer hoặc subagent độc lập.

| Rủi ro cần nghi ngờ | Bằng chứng và kết quả |
|---|---|
| Launcher cũ tự bật peer dissemination, data mule | Entry point V313 gọi thẳng runner. Cả hai tắt trong YAML; JSON GPU 64/1024 world xác nhận False; test real two-hop DATA khi tắt cả hai PASS |
| Nhiều config PHY/MAC sai khác UavNetSim | YAML mission V313 loại TX power, noise, CCA và loss, thay bằng generator/contract nguồn V311; test generator --check PASS |
| Vẫn lén có Greedy hoặc path-vector được bật | Giao diện production từ chối protocol override, runner hiệu lực kiểm tra DSDV, CUDA test source contract PASS |
| Thay YAML scenario/learner không đổi phiên bản | Hash SHA256 của cả hai được kiểm trước chạy và trong runner; test cố tình thay file PASS (phát hiện) |
| DSDV route không giống quy tắc của source | Bounded oracle test dùng class DSDV/Greedy gốc, mất link, retry TTL, MAC DATA qua 2 hop và CPU/CUDA cùng seed PASS; toàn bộ SimPy parity chưa chứng minh |
| Replay 500000 slot không chia hết cho 1024 | Dùng 499712 slot FP32, kiểm tra kích thước và smoke thật trên GPU 1024 world PASS |
| PDR chỉ đo ở thế giới cuối cùng khi đã reset | V313 bổ sung bộ đếm cumulative qua GPU selective reset, tách completed với active, kiểm test CPU/CUDA |
| Lần khởi tạo thế giới bị tính nhầm một completed episode | Chỉ ghi completed khi radio now > 0; test PASS |
| Packet chưa nhận khi reset bị nhầm là nhận | Counters ghi censored packet, active riêng; nếu cohort invalid sẽ không trả PDR khoa học |
| Held-out vô tình dùng routing cũ/q64 | Đã sửa evaluator dùng DSDV + A2A + source guard y hệt training, test chạy thật CPU và GPU PASS |
| No-shield bị nhận nhầm là an toàn không va chạm | KHÔNG chứng nhận. Smoke 1024 world đã có safety_gate_pass=false; collision được trừ reward theo Zhang |
| Full20K hoặc heldout1000 đã được thực hiện | CHƯA CHẠY; chỉ cấu hình production cùng các smoke test ngắn đã hoàn tất |

## Bằng chứng thực hiện

- Sandbox CPU broad: **159 passed, 29 skipped, 1 frozen-history deselected**, file evidence/sandbox_cpu_159_pass.log.
- GPU RTX 3060 selected CPU/CUDA source/regression: **116 passed**, file evidence/gpu_cuda_selected_116_pass.log.
- 100x Solo critical network selected gates: **4/4 PASS**, file evidence/100x_solo_v313_final.json, chỉ SELF-REVIEW.
- Canonical 64 env × 5 steps: **4 updates MATD3 thật**, source guard PASS; summary JSON trong evidence.
- Canonical 1024 env × 2 steps: FP32 compact replay 499712 slots, integration PASS, không update vì thời lượng ngắn.
- Held-out function chạy 2 independent world × 3 steps, seed 10044 trên GPU với DSDV/A2A; chưa phải full 1000-world final.
- Phần chưa tương đương gốc: DSDV triggered-update và một số SimPy event/receiver capture ordering, Random Python vs SplitMix64; Sionna RT và đa kênh không được bật.

GitHub chưa push; full training 20k chưa chạy; không có checkpoint được tạo cho người dùng.
