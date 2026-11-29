# V168 — Báo cáo cuối kiểm toán kịch bản UAV, lỗi và xung đột (30/11/2026)

## 1. Phạm vi và nguyên tắc chốt

Source kiểm toán: GitHub truongdaoanhduy/uav_network, nhánh experiment/v168-independent-v167-conflict-audit-20261130, commit f6d400cb4ddbf55ded4301f3dc8cac9a8f9a9a81.

Kịch bản và learner đã khóa 6/6 SHA-256, tag scenario-v157-v160-frozen-20261129, commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f, không sửa YAML, canonical, V147/V149, per-coordinate Adam hoặc config learner. Kịch bản: bản đồ 1km x 1km, 6 UAV fixed altitude 50m, 15 mục tiêu tĩnh, DS belief20x20, 1 GCS cố định, 1000 bước 1 giây, hai action học XY, network fixed PHY/MAC surrogate, PEER semantic OFF và TX fixed0.1W.

V168 không tuyên bố đã chứng minh không tồn tại bug trong mọi trạng thái, không chứng minh UavNetSim bit/event-exact, chưa hiệu chuẩn thực địa hay chứng minh safety hình thức. GO ở đây chỉ là nghiệm thu kỹ thuật có phạm vi để bắt đầu Pilot, không phải nghiệm thu toàn bộ kết luận khoa học.

## 2. Phân biệt 54 mục trong hồ sơ

Sổ V168_54_ISSUE_REGISTER_DETAILED_VI.md ghi 54 dòng mục cùng RootCause, Impact, Resolution, Evidence, file hash và dòng nguồn: 45 mục lịch sử V166 (nhiều mục là giả định nghiên cứu, không phải bug), 6 lỗi N001–N006 từ V167, 3 lỗi bổ sung N007–N009 từ V168. Một số mục V166/C001–C003 bị N001 và N003 mở rộng; không được báo là 54 lỗi còn tồn tại.

## 3. Sáu phát hiện V167 và kiểm chứng độc lập

N001 P1 — thiếu fail-closed type/range cho max_events, seed, flag bool, dt_s và tổ hợp peer/mule. V167 bổ sung kiểm tra; V168 bổ sung ranh giới seed/float32 bên dưới.

N002 P1 — heldout eval không kiểm tra Warp sticky packet-event overflow khi world.step() chạy với host guard false. V167 thêm kiểm tra world.network.data. V168 thử thực trên RTX3060: cố tình đánh overflow=1 sau một bước Warp thật, evaluator raise RuntimeError ngay step1, active_overflow_worlds=1. Log và JSON ở evidence/gpu/from_vast.

N003 P1 — launcher V157 chỉ ghim hash bốn tệp, bỏ sót V149 per-coordinate Adam và learner YAML; launcher V151 thiếu MATD3 inactive mask. V167 pin đủ sáu, V168 xác minh exact SHA6/6 và cả hai thuật toán dry-run 2000 episodes đúng scenario/horizon/mask.

N004 P1 — khởi tạo Warp world trong train chưa nằm trong current Torch CUDA stream. V167 dùng wp.ScopedStream; V168 giữ nguyên semantics khi rút ngắn 500-line runner. V161 actual RTX3060 smoke test cả hai thuật toán kèm heldout nondefault stream PASS.

N005 P2 — CLI báo sai tên --eval-interval, dry-run tạo thư mục và đòi disk5GiB dù không train. V167 sửa; V168 dry-run không tạo thư mục, không bị preflight false alarm.

N006 P2 — training Warp world vẫn giữ VRAM khi final 1000-env heldout tạo world mới; test V165 thiếu importorskip Warp. V167 giải phóng trước heldout; V168 GPU smoke và test riêng PASS. Chưa đo trực tiếp mức VRAM tiết kiệm tại 1024env +1000eval, chỉ xác nhận thứ tự code và đường chạy nhỏ hoạt động.

## 4. Ba lỗi V167 bị bỏ sót, tái hiện rồi vá trong V168

N007 P1 — SEED ALIAS / RF BOUNDARY. V167 chấp nhận seed bất kỳ >=0. Warp kernel dùng signed32, seed=0 và 2**32 tạo cùng hash khởi tạo, seed=1 và 2**32+1 trùng nhau. V167 đồng thời chấp nhận finite dB=1e308, nhưng chuyển đổi sang linear bằng pow gây OverflowError khi world init. N007 mới FAIL8 PASS7 trước sửa; sau sửa PASS15. V168 chặn seed ngoài 0..2147483647 và dB không biểu diễn được dưới dạng finite normal float32. Seed44 và các hằng PHY frozen không thay đổi.

N008 P2 — POLICY SOURCE. V167 tăng run_v151_episode_rollout.py từ dưới 500 lên 513 dòng; 2 bài test kiến trúc repo FAIL. V168 trích guard ra v168_overflow_guard.py và viết gọn phần dùng CUDA stream, giữ runner đúng 500 dòng. Không bỏ chức năng kiểm tra overflow; đúng AST regression V167.

N009 P1 — SOURCE INTEGRITY. V167 thay 9 file nhưng chưa cập nhật SOURCE_SHA256_MANIFEST.json, khiến 2 bài full-suite fail. V168 stage đúng mọi source, tạo lại root707 và research144 manifest, policy709 source files với 0 vi phạm; cold unzip test sẽ xác thực thêm.

Test chính thức trên V167 source sau patch gốc: 1004 PASS, 4 FAIL, 34 SKIP, 203 subtests. Trên V168: full pytest hai lượt độc lập, mỗi lượt 1023 PASS, 0 FAIL, 34 SKIP, 203 subtests; 71 target regression PASS. 34 skip không được coi là PASS.

## 5. Bản đồ, sensing, DS và reward còn giới hạn gì?

Bản đồ tổng hợp 1km² và geometry 5 tòa nhà tròn của kịch bản chuẩn; target tĩnh, 15 mục tiêu; không mô phỏng gió, terrain/DEM phức tạp hay chuyển động nạn nhân. Camera FOV radius50m với Pd0.85/Pf0.03 và vật cản hình trụ chưa là ROC cảm biến thực.

DS raw_u16_count tích lũy evidence ở cùng cell từng giây; nếu quan sát liên tiếp tương quan thì confidence có thể quá tự tin. Dữ liệu của 6 UAV cũng có thể tương quan khi cùng nhìn một cell. Đây là khoảng trống kiểm định độ tin cậy ECE/Brier/FDR, không phải bằng chứng code crash. Ablation đề xuất: cooldown/temporal discount trong cùng UAV, cautious/dependence discount giữa UAV, reliability diagram, calibrate Pd/Pf. Thực hiện sau Pilot và trên branch scenario khác; baseline V157 frozen giữ nguyên.

Reward khám phá first-visit trong thế giới không bằng GCS-delivered coverage. TP-ever latch reward và TP-active terminal khác nhau khi confidence đổi; false-positive penalty first-ever và hold penalty cần giải thích. Lambda energy explicit bằng 0 nhưng pin vẫn tiêu thụ; không được gọi là tối ưu TX power theo RL.

## 6. UavNetSim-v2 gốc và mạng Warp: những khác biệt phải ghi trong paper

Mã gốc thực thi từ Zihao-Felix-Zhou/UavNetSim Git commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed, pyproject version2.0.0, SimPy4.1.1. V168 chạy lại 4 actual original packet-event cases (single_1024/single_312/collision_312/ack_loss_312), 2 node-count TTL controls, và ba full original Simulator 3UAV x2second seeds44/45/46, tổng9 exit0. Raw JSON/log nằm evidence/upstream.

Khác biệt cố ý và thực tế:
- Upstream DATA 1024B + lower headers 464bits ->8656bits/2Mbps =4328us; Warp DS compact 280+32us per semantic entry, không thể so PDR/airtime trực tiếp như cùng bitrate+payload.
- Original upstream Channel _evaluate() per-packet SINR/capture, Warp first RX lock khi capture OFF; V165 opt-in strongest same-slot capture ON không hỗ trợ mọi partial overlap/late preamble.
- Original SimPy CSMA_CA randint(0,CW-1) so với Warp default 0..CW; queue upstream200 so với Warp64, route Greedy/DSDV upstream khác HELLO/DV to GCS.
- Original UavNetSim tăng ttl tại mỗi MAC unicast attempt; receiver drop theo n_drones+1. Warp tách HopTTL khỏi retries có cơ sở semantic, nhưng không phải parity original.
- A2A upstream LoS free_space pathloss exponent2 và urban NLoS exponent3 plus12dB; Warp có binary_nlos/multi_obstacle/rf_opaque hình trụ tổng hợp. Formula có phần tương tự không đồng nghĩa cả channel/protocol 100% giống original. Sionna RT tùy chọn upstream không chạy trong 3-node A2A validation.
- Runtime Warp MAC network step duration1e6us trước update UAV motion và refresh gain. Link trong một tick quasi-static, ở vmax15m/s có thể ảnh hưởng packet delivery; ablation 0.25/0.5/1.0sec cần branch mới.
- MAC và PHY trong Warp được gọi là parameterized 7-state IEEE 802.11b DCF surrogate, KHÔNG phải bản port hoàn chỉnh UavNetSim-v2 hay chứng nhận IEEE conformance.

## 7. Safety shield, power và chuẩn trích dẫn

Shield 66 candidate, safe distance50m, dt1sec, vmax15m/s, accel5m/s², finite backup; empirical fail-closed safety, không có formal continuous-time control barrier function theorem. V168 3 stress CUDA: boundary_push, command_churn, random_exploration, mỗi 1024env x1000step, tất cả 0 safety failure,0 Warp overflow,0 nonfinite, reward ledger error <2e-6. Đây là kiểm tra finite benchmark, không bảo đảm mọi corridor hay dynamic disturbance.

Mô hình propulsion rotary wing tham khảo Yong Zeng, Jie Xu, Rui Zhang (IEEE TWC2019), không phải thử nghiệm đo pin thật. Tham số pin, PA và RX circuitry surrogate cần sensitivity. UavNetSim gốc energy defaults khác kịch bản; không buộc Warp sao chép nếu mục tiêu không phải bit-exact original. Hướng reviewer Q1: diễn giải research gap từ prior literature, ablation khoa học, không tự gán CORE A* cho journal, cần năm/quartile/ngành phù hợp.

Nguồn: original code https://github.com/Zihao-Felix-Zhou/UavNetSim ; IEEE TWC2019 https://doi.org/10.1109/TWC.2019.2902559 ; CSMA/CA capture https://arxiv.org/abs/0710.5242 ; UavNetSim-v1 https://arxiv.org/abs/2507.09852 ; DS & AoI Electronics2026 https://www.mdpi.com/2079-9292/15/9/1875 ; Zhang IEEE T-IV https://ieeexplore.ieee.org/document/10388472 .

## 8. Warp parallel MARL — chuẩn bị Pilot và vấn đề cần giám sát

RTX3060 Vast host31GiB RAM/VRAM12GiB dùng được với V157 frozen. Replay 500000 transitions CPU FP32 khoảng12.409GiB; local Ubuntu chỉ ~7.5GiB không đủ. E1024/R500K = 488.28125 vector steps trong FIFO, thấp hơn horizon1000, không phải code bug; có rủi ro replay phase skew/critic overfit.

MATD3 và MASAC CUDA thật mỗi algorithm2 critic updates và4 deterministic heldout episodes PASS; chưa chứng minh convergence hay policy cải thiện. Nên Pilot V157 frozen E1024/R500K seed44 cả hai, log critic loss, actor saturation, pre-tanh, MASAC alpha, reward ledger, active safety, coverage vs GCS-delivery, PDR/AoI, replay phase. Sau Pilot mới quyết định ablation E512/R512K hoặc 1M hay thay đổi LayerNorm/UTD trên nhánh độc lập.

V168 E4096x1000 gentle patrol frozen seed46 PASS 51.628s; 0 safety, overflow, NaN, ledger difference, mọi trường JSON ngoài elapsed_sec và world_steps_per_sec KHỚP tuyệt đối V166 trước sửa. Lệnh V157 dry-run cả MATD3/MASAC episodes2000 H1000 seed44 không tạo runs_dir, chọn đúng masked learner và 6 SHA. Pilot 2000 episodes và multiseed chưa thực thi trong gói này.

## 9. Các bước nghiệm thu

Bước 1: Pin version source commit f6d400..., tag frozen và 6 SHA. Bước 2: full pytest và source manifest check, project policy. Bước 3: ba CUDA adverse controls và E4096 endurance seed46. Bước 4: thử CUDA live overflow fault injection và MATD3/MASAC smoke. Bước 5: đối chiếu original SimPy source/payload/capture/TTL, không claim parity đầy đủ. Bước 6: cold extract ZIP không có Git và lặp full suite. Bước 7: bắt đầu Pilot trên branch training riêng.

Phán quyết: ENGINEERING GO cho frozen 2-action XY baseline với bằng chứng giới hạn rõ ràng. SCIENTIFIC OPEN cho calibration, independent DS, radio packet fidelity, formal shield, OOD map và long-horizon multi-seed learning. Không khẳng định mã không còn bất kỳ bug nào trong thế giới chưa thử.
