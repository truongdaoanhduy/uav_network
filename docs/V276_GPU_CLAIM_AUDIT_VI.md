# V276 — Kiểm toán có đối chứng GPU các cáo buộc về UAV_NETWORK_V275_H1000

**Phạm vi nguồn:** bản V275 chính thức từ GitHub `truongdaoanhduy/uav_network`, commit `1da15fba4063c2f17e89ab16e70fc42c51132f50`, checkout tách biệt trên Vast `/workspace/uav_v275_claim_audit_20261206`. Sau khi đo V275 gốc, cùng checkout mới được thay **một module** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py` để kiểm chứng bản sửa V276. V275 Git branch và Release gốc không bị sửa. Tất cả output `raw/*.json`, `logs/*.log` được copy từ GPU về ZIP, không phải số bịa.

**Thiết bị:** NVIDIA RTX 3060 12 GiB, Warp 1.18.0, CUDA; Python venv `/workspace/uav_v265_audit_venv/bin/python`. Venv GPU này **không có PyTorch**, do đó không hề xác nhận MATD3/MASAC long training, BatchNorm với CUDA hoặc Kaggle T4×2. Python CPU Sandbox `/home/aduy/miniconda3/bin/python` có PyTorch 2.7.1. Không có subagent hoặc AI reviewer độc lập; đây là **SELF-REVIEW** với chạy tool thực.

**Nguồn cáo buộc:** người dùng đã dán một bản tóm tắt đề cập 24 vấn đề; **không có ZIP 4 báo cáo/24 dòng gốc đi kèm**. Chỉ các nhận định hiển thị trong lời dán được kiểm tra, kèm phân tách nội hàm. Bảng `verdict_matrix.json`/`verdict_matrix.csv` có 29 nhận định nhỏ. Không được tuyên bố đã trực tiếp đọc 4 báo cáo chưa nhận được.

## 1. Kết quả được xác minh GPU

| Mệnh đề | Test/điều kiện cụ thể | Kết quả | Đánh giá |
|---|---|---|---|
| Lost E2E ACK khóa mọi mạng 10s | Đặt pending ở UAV0→GCS, test `dirty_gcs` tại 0, 5, 9.999999, 10 s | 0/0/0/1; mạng chỉ cấm **DATA mới của một UAV tới một đích**, transit/HELLO không được test này chứng minh là bị khóa | **Đúng một phần**, có tradeoff stop-and-wait |
| GPU chọn cell ID thay vì mới nhất, làm starvation | 80 cell dirty; low ID0..61 liên tục cập nhật, high62..79 generation1000; 6 vòng ACK thành công | V275 **6/6 vòng gửi chỉ 0..61**, high18 luôn watermark −1 | **Bug fairness đã tái hiện** |
| DS ngưỡng tương đương 2 quan sát dương ròng | 100 cặp (p,n) từ0..9 bằng Warp GPU, đối chiếu CPU DS | 0 mismatch, max tuyệt đối (1.23·10^{-7}) | **Đúng** cho cấu hình mf=me=.8, confirm.9, ignorance ceiling.2 |
| FP 3.5–4.4/episode | 512 worlds, 360 ô KHÔNG có target, mỗi ô 2/4/8/16 lần i.i.d Pf0.1 | mean FP ever 3.57/4.26/4.41/4.42 | **Chỉ đúng** mô hình tất cả 360 ô được quan sát; không phải V275 thực tế |
| FP thực với trajectory đứng yên | 32env ×seed44,45 ×cooldown0/5, H1000 | gốc **0.094 FP/episode**, cooldown5 **0.156**, trung bình khoảng10 ô được thấy, 0 failed/overflow | Không có cơ sở kết luận V275 luôn 3–4 FP |
| Cooldown5 cải thiện mục tiêu | 32 matched oracle A* scenes, seed44/45, có `return_home`, 600ticks | V275 **39.906/40, 29/32 đủ40**; cooldown5 **37.875/40, 3/32** | **Bác bỏ việc bật cooldown 5 một cách mù quáng** |
| V275 mạng không thể đưa 40 target về GCS | cùng A* trên 32 scenes, về GCS vs không về | `return_home`: **39.906/40, 29/32**; `no_return`: **24.969/40, 0/32** | **Mệnh đề tuyệt đối sai**; oracle không phải learned policy |
| Near-wall target 2.26% | 300 seed44 world = 12,000 targets sinh bởi Warp | **270/12000 =2.25%** cách building <2m; **0** nằm trong building; 0 geometry errors | Số liệu hình học đúng, suy luận unreachable **không có bằng chứng** |
| Rooftop là rf_opaque 100% | Một link xuyên mái 110m, UAV50m, Warp PHY | rooftop gain (3.576·10^{-14}) (khác 0), ideal SNR **−20.89dB**; opaque gain=0 | Không tương đương số học, dù link ví dụ không đạt 6dB |
| A2A ideal eligible ≈9.89% | 1024 random maps, 2 seed ×512, cùng code V275 | A2A 6dB baseline seed44=9.6875%, seed45=10.0911%; trung bình **9.8893%** | Đúng **ideal link SNR**, KHÔNG PHẢI PDR/MAC hay throughput |
| H1000 năng lượng nonbinding | GPU hover 32env/seed, 1000 ticks; random geometry | còn khoảng **36,508 J** mỗi UAV, completed by horizon; không có failed | Đúng với action đã thử; **energy code không bị dead** |
| Sửa chỉ packet backlog >62 thì có tụt mission? | 4 paired oracle trial, 16env×seed44/45×no_return/return_home, V275 vs patch | Không thay đổi mean GCS hay số full40 trong các paired scene; tất cả 0 failed/overflow | **PASS trong phạm vi 64 paired trials** |

**Không được gộp các test khác nhau thành cùng một claim**, đặc biệt PDR vs ideal SNR, FP i.i.d vs mission, oracle target positions vs policy của MATD3/MASAC.

## 2. Thay đổi source đã thực sự được áp dụng — V276 candidate

**Chỉ sửa:** `research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py`.

- Nhánh chính `enable_data_mule == 0` (V275 chọn) giữ nguyên wire protocol và ACK custody; backlog ≤62 giữ thứ tự gốc để tránh thay đổi hành vi không cần thiết.
- Khi có trên62 dirty own-origin entries, chọn top62 generation mới nhất; tiebreak cùng generation theo `cid`. Kernel dùng threshold binary search thay vì đưa toàn bộ buffer về CPU.
- Các testcase giả lập source phải kiểm chứng: `tests/test_v276_backlog_newest_first.py` (CPU + CUDA) và `scripts/audits/v276_fixed_priority_gpu.py`. Ca ACK 6 vòng: sau vòng 1 **18/18 high-ID đã ACKed**, các vòng sau pending slot cleared.
- Data-mule tùy chọn vẫn giữ thuật toán cũ (không thay nhánh dùng các nguồn khác nhau).
- **Chi phí thực nghiệm:** ở backlog80, phép đo chỉ `clear + inject` cho **32env×6senders×60rounds**, V275 0.144ms/vòng, V276 0.550ms/vòng, **~3.81× chậm hơn riêng kernel này**. Đo thêm **E1024×6 UAV×80 dirty×24 vòng** trên RTX3060: V275 **0.363ms**, V276 **1.389ms**, **~3.83× chậm hơn**. Đây là kernel local isolated, **không suy ra tốc độ full training**, không áp cho mọi step. Các benchmark backlog40 có nhiễu/run-order lớn, không dùng để kết luận speed.
- **Giới hạn:** nếu hơn62 ô có generation **bằng nhau**, vẫn ưu tiên cell ID nhỏ; fix không phải fairness round-robin hoàn chỉnh. Với K>62, current design cũng không chứng minh freshness toàn cục nếu data-mule bật. Cần thêm empirical backlog distribution trước khi chốt hiệu năng full20k. V275 canonical không bị overwrite.

**Các thành phần KHÔNG tự sửa:** AoI decay, Pd/Pf, reward first_visit, action2D, obs553, safety shield, rooftop PHY, HELLO-DV, BN stats, replay, pin và route TTL. Không có bằng chứng đủ mạnh cho thay đổi lớn MDP/protocol; tắt AoI–DS là quyết định nghiên cứu cho static target. Các thử nghiệm chỉ cho thấy tradeoff, không phải cứ có nguy cơ là P0 bug.

## 3. Những nhận định quá mức của bản audit dán vào

- **“5 paper ghép xung đột nhau”**: không thể chứng minh chỉ từ việc các mô hình đến từ nhiều bài khác nhau. Mỗi tầng phải ghi rõ giả thiết và miền áp dụng; không được tuyên bố là tái lập nguyên paper.
- **“DS log-sum-exp đúng tuyệt đối Zhang Eqs(10–17)”**: một số công thức DS phù hợp Zhang 2024 Eqs(10–12), nhưng cả chuỗi 10–17 không đồng nghĩa implementation gói tin, ACK, routing giống Zhang.
- **“Zeng max184.49 W nên mô hình chết”**: dưới mode hiện tại, công suất hover ~184.49 W gồm xấp xỉ RF own airtime 100%; khi bay v15m/s prop steady thấp hơn. Chỉ chứng minh **pin không binding** ở H1000, không chứng minh implementation dead. Full-tick preflight vẫn là guard.
- **“Rooftop single-edge vi phạm mọi trường hợp”**: theo ITU-R P.526-16, tòa mái phẳng cần đối chứng double-edge/phản xạ; không có cơ sở gán toàn bộ link có một góc 65.6° hay kết luận mô hình hoàn toàn opaque. Trình bày là approximation; không giả vờ là ray-tracing.
- **“GPU hơn chuẩn IEEE và UavNetSim 100%”**: surrogate Warp không thể gọi là tiêu chuẩn IEEE đầy đủ chỉ vì chọn một số constant giống UavNetSim. Upstream có Sionna RT tùy chọn và DSDV thực, V275 có HELLO-DV tự thiết kế.
- **“Replay 512steps gây catastrophic forgetting”**: phép chia đúng, nhưng cơ chế learning không thể được chứng minh chỉ bằng độ dài buffer, chưa train full20k.
- **“Copy BN running_stats là bug”**: code có copy sau actor update, nhưng đây là cách giữ statistics cho actor target eval; phải đo so với lựa chọn khác chứ chưa thể gọi là lỗi.
- **“0.5·wsum·a_max ở shield Pass3 chắc chắn là bug”**: biểu thức có trong code, chưa có safety counterexample hoặc chứng minh sai bất biến. Không thay safety để thử may rủi.
- **“ROUTE_TTL 2.0 nên hạ 1.2”**: hoàn toàn chưa có ablation PDR/churn overhead; không đổi.
- **“Bật AoI EWMA/cooldown bắt buộc”**: AoI EWMA là option cho thế giới có động thái, target V275 static; cooldown5 thực tế làm giảm nhiệm vụ trong paired oracle.

## 4. Những điểm thật sự cần theo dõi

**Ưu tiên 1 — đã sửa có điều kiện:** starving evidence khi DATA >62. Kiểm tra thêm tải thực E1024, tần suất và độ trễ vì kernel chậm khi backlog lớn. Nếu throughput full training không đạt, cần thiết kế round-robin/priority queue giá thấp hơn và đo cùng scene.

**Ưu tiên 2 — thực nghiệm khoa học, không phải bug đã xác định:** rooftop ITU single-edge approx so với double-edge/Sionna RT; lost-ACK stop-and-wait 10s và route partitions; thiếu học communication do chính thiết kế 2XY actions; false positives khi revisit dày; replay ratio/time correlation; BN actor ablation.

**Ưu tiên 3 — nghiên cứu chứng minh chính thức:** 5–10 seed MATD3/MASAC trained, Kaggle T4×2, 1000 eval scenes, 40/40 GCS target, oracle gap, PDR conditional vs actual mission delivery. **Chưa hoàn thành** các bước này. Đã chạy thêm pilot learner trên CPU (MATD3 Hidden-BN, MASAC: 3 gradient updates + 1 held-out eval mỗi thuật toán, đều PASS), nhưng không dùng pilot làm bằng chứng cho hội tụ. Không dùng kết quả 600tick oracle thay thế learning curves.

## 5. Reproduce và bằng chứng

Bản V275 gốc: branch `experiment/v275-horizon1000-fullsource-20261205`; bản có patch là branch V276. Mọi script bắt đầu `scripts/audits/v276_...`; xem thêm `audit_artifacts/v276/README.md`.

- V275 source baseline CPU/GPU: `scripts/audits/v276_claim_probe_gpu.py`, `v276_repeated_priority_gpu.py`, `v276_fp_iid_gpu.py`, `v276_geometry_gpu.py`, `v276_h1000_actual_gpu.py`, `v276_priority_perf_gpu.py`.
- V276 GPU patch: `scripts/audits/v276_fixed_priority_gpu.py`, `tests/test_v276_backlog_newest_first.py`.
- Paired oracle: `scripts/audits/v268_oracle_route_gpu.py` với args `--config research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml --envs 16 --seed 44|45 --steps 600 --device cuda:0 --speed 7 --return-home`; bản cooldown5 dùng temporary YAML có thêm `sensor_revisit_cooldown_steps: 5`; KHÔNG thay YAML gốc.
- V276 regression CPU **327 passed, 73 skipped** (GPU tests skipped trên Sandbox), sau thay code.
- CUDA selected tests: **16 passed** `tests/test_v276_backlog_newest_first.py`, V275 cũ **30 passed, 1 skipped, 1 deselected** high-risk.
- V275/V276 GPU smoke `envs=1024, steps=12`: PASS không failed/overflow/NaN; learner không chạy. Không chạy train full20k hoặc dual T4.

### Trích dẫn khoa học nên dùng đúng phạm vi

- Zhang et al., Drones 2024, semantic episodic memory DS evidence: https://doi.org/10.3390/drones8080393
- Zeng, Xu & Zhang, IEEE TWC 2019, rotary-wing energy: https://doi.org/10.1109/TWC.2019.2902559
- ITU-R P.526-16 single/multiple diffraction: https://www.itu.int/rec/R-REC-P.526-16-202511-I/en
- UavNetSim source: https://github.com/Zihao-Felix-Zhou/UavNetSim
- Xue et al., Electronics 2026: https://doi.org/10.3390/electronics15091875

**Kết luận:** không có bằng chứng để tự sửa hàng loạt 24 cáo buộc. **Có 1 bug fairness packet-selection được tái hiện và sửa ở nhánh V276 với bằng chứng GPU**, nhưng patch có tradeoff chi phí chưa đủ để gọi tối ưu hoặc production-ready. V275 vẫn được bảo tồn để đối chứng.
