# V305 — Kiểm toán GPU E2E ACK, W=1/2/4 và đối chiếu UavNetSim

Ngày kiểm toán: 07-12-2026, GMT+7. Phương pháp: SOURCE-FIRST, TDD (test đỏ trước khi sửa), Warp CPU + NVIDIA RTX 3060 CUDA, tự phản biện của cùng một trợ lý (SELF-REVIEW; không phải phản biện độc lập).

## 1. Nguồn và phạm vi

Code phát triển: branch experiment/v305-gpu-ack-e2e-window-20261207, xuất phát commit V304 8eeb387. Đã dùng hai máy độc lập:
- Sandbox: /home/aduy/Documents/NCKH/UAV_V278_OBS_ABLATION_20261206; Warp 1.18.0, CPU.
- Vast RTX 3060 12 GiB: /workspace/uav_v300_a2a_network_audit; Warp 1.18.0 CUDA; đối chiếu SHA256 của tám file production V305 với Sandbox, tất cả khớp.
- UavNetSim thật: /workspace/UavNetSim_V297_PIN_C2703F24, commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed. GitHub https://github.com/Zihao-Felix-Zhou/UavNetSim ; bài báo https://arxiv.org/abs/2507.09852 .
- Nguồn nguyên lý outstanding/ACK được tham khảo chứ không port: RFC9002 https://www.rfc-editor.org/rfc/rfc9002.html . Không gọi W2/4 là chức năng có sẵn trong UavNetSim hay QUIC.

QUAN TRỌNG: no-network/blackout ĐƯỢC PHÉP trùng vùng building. V305 KHÔNG chỉnh random_scene_v230 và không áp ràng buộc không chồng lấn. Building và no-network là hai lớp vật lý độc lập. Cách tính blackout hiện tại là endpoint-based (radio endpoint trong blackout => gain=0), không phải tích phân nhiễu dọc tia truyền.

## 2. Các thay đổi đã thực hiện

S1 ACK/custody từ V304: kiểm tra relay hop-limit, visited-loop, queue và duplicate đã tiếp nhận trước khi quyết định gửi hop ACK; source UavNetSim Greedy/DSDV. Lưu ý đây là UavNetSim-style forwarding admission ACK, KHÔNG khẳng định ACK tầng MAC chuẩn IEEE 802.11 tự nó chuyển custody.

V305 E2E tùy chọn:
- W=1 là MẶC ĐỊNH và baseline frozen.
- W=2 hoặc W=4: mỗi destination có W pending slots độc lập, mỗi slot gắn sequence number, destination và snapshot nhiều origin/cell/generation. ACK ngược thứ tự đối chiếu đúng sequence và snapshot; watermark chỉ tăng, không giảm.
- Cùng origin/cell/version đang chờ ACK không được đưa vào packet pending thứ hai; snapshot không bị ghi đè khi còn hiệu lực.
- Các cấu trúc Warp SoA, GPU memory preflight, Python memory budget được tính lại đúng W. Kiểm tra đầu vào W chỉ nhận 1, 2, 4.
- CLI run_v81_real_rollout.py bổ sung --e2e-window {1,2,4} (chỉ cho V298 opt-in). Hàm heldout evaluation trong episode_metrics_v87.py dùng đúng W của training. Effective manifest từ V304 cũng bao gồm W và giữ override peer/mule trung thực.
- Không thay K=62, Q64, packet header v300_legacy, force action, reward hay bản đồ mặc định.

## 3. TDD và kết quả test

- Test trước code RED: constructor chưa hỗ trợ window_per_destination, chứng minh tính năng chưa có.
- Sau code GREEN: trên Vast, riêng test_v305_e2e_window.py, test_v305_gpu_ack_e2e.py và test_v305_pdr_bucket_limit.py có 36/36 PASS gồm test thực CPU lẫn CUDA.
- Suite GPU chọn thêm V304 ACK/geometry, V298 upstream A2A PHY và test V305: trước khi thêm PDR limitation test 59/59 PASS.
- Sandbox CPU broader regression V251/V264/V269/V293/V295/V297/V298/V300/V302/V304/V305: 120 PASS, 31 DESELECTED; 31 không được gọi là PASS (CUDA/frozen/source-SHA gate hoặc trường hợp khác do bộ lọc chỉ định).
- 100x risk-gate tự kiểm toán (không phải subagent độc lập): 3/3 PASS, bằng chứng 100x_selected_gates.json.
- Các case đang chạy CUDA source cụ thể kiểm tra: hop exceeded, route revisit, queue full, duplicate admitted while queue full, GCS nhận DATA pack 8 bytes/entry, E2E ACK monotonic, duplicate DATA, delayed ACK, stale ACK after slot reuse, reverse ACK W2/4.
- Source-integrity frozen V297 fixture gắn SHA của V297 cũ không còn hợp lệ cho kernel V305 đã sửa; test SHA này FAIL nếu dùng làm current-source gate. Giữ nguyên bài test cũ và không đổi hash fixture.

## 4. W=1 không đổi về hành vi trong đối chứng

Đã dựng V304 cũ và V305 mới trên cùng Vast, cùng CUDA, cùng seed/route/input, 32 env, 60 network ticks. SHA256 của 19 tensor trạng thái/đếm (bao gồm q_word0/1, q_count, pending_word0/1, pending_seq, pending_valid, GCS ledger, ack_origin_gen, stats MAC/E2E, radio state) trùng hoàn toàn 19/19. Cả hai: GCS DATA=256, MAC ACK=512, E2E ACK=256, retry=14, drop=0. Chỉ chứng minh bit-exact trên đường test này, không chứng minh tương đương với mọi reachable state.

Tệp frozen_v304_w1.json và new_v305_w1.json chứa hashes và counters.

## 5. Kiểm chứng toàn flow MATD3 GPU có bản đồ

- 4 env x 8 steps, có learner updates và heldout 2 episodes, cả W1/W2/W4 đều V84_ROLLOUT_COMPLETED, không overflow, world manifest đúng W; heldout GCS delivery 0 vì quá ít thời gian, KHÔNG dùng để đánh giá mức học.
- 1024 env x 5 steps, horizon cấu hình 1000, có 5 MATD3 learner updates, W1 và W4 đều hoàn tất, không lỗi; KHÔNG phải full horizon 1000 bước hay full 20K episodes.
- Bằng chứng mission_cuda_4_w*.json và mission_cuda_1024_w*.json. Hệ số packet delivery/hội tụ MATD3/MASAC trên randomized urban scene vẫn chưa được xác minh.

## 6. Source-first: original UavNetSim SimPy vs V305 Warp CUDA

UavNetSim SimPy nguyên bản và Warp V305 đều chạy trường hợp kiểm soát DATA airtime 312 microseconds:
- single312: một DATA đến, một hop ACK đến, aggregate MATCH.
- collision312: hai DATA đến sau retry, hai hop ACK đến, aggregate MATCH.
- ack_loss312: không có ACK được source nhận. Nhưng SimPy chỉ PHÁT 2 ACK, Warp PHÁT 5 ACK; xử lý hop TTL và thời gian drop khác, strict parity FAIL.
- 312us chỉ là kiểm soát timing: upstream DATA chứa 20 bytes payload, Warp DATA chứa một DS entry 8 bytes + header legacy; KHÔNG phải byte-identical.
- UavNetSim default 1024-byte DATA, queue200, Greedy/DSDV. Warp có DS codec riêng, queue64, HELLO/path-vector riêng, interference peak thay vì upstream overlap-weighted. Không dùng kết quả này để khẳng định hoàn toàn tương đương UavNetSim.
- Tệp upstream_simpy_* và warp_cuda_* là trace thật từ test vừa chạy lại với source pin.

## 7. Kết quả tải W chính xác, 1024 GPU worlds, K62

Hai loại thử KHÁC NHAU:

**A. Burst ngay đầu: không công bằng cho so sánh W**
Mỗi UAV có thể gửi W packet ngay thời điểm đầu, do đó W4 được OFFER 4 lần packet của W1.
Tại 100ms: W1 offered6144 GCS6144; W2 offered12288 GCS12288; W4 offered24576 GCS24567 E2E24454, pending122. Không overflow. W4 hoàn tất cả 24576 khi đợi đến 200ms. Đây KHÔNG là chứng minh W4 làm thuật toán mạnh gấp 4 lần.

**B. Equal-demand / equal-injection opportunity, công bằng hơn**
1024 worlds, seed44/45/46, 6 UAV+1 GCS, 400 evidence entries ban đầu mỗi UAV (2.457.600 toàn bộ), static all-connected channel gain, K62/Q64, 1 cơ hội inject/UAV/1ms, thời gian 250ms, W là biến số chính. Lưu ý static network-only chưa có blackout, chuyển động và sensing mới; tốc độ walltime không so sánh trực tiếp với full training.

Seed44 tại 250ms:
| W | GCS received unique origin-cell entries | GPU wall s | Retries | Drops | MAC overflow |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.457.448 / 2.457.600 | 0,4753 | 6279 | 1 | 0 |
| 2 | 2.457.262 / 2.457.600 | 1,7899 | 7941 | 1 | 0 |
| 4 | 2.457.262 / 2.457.600 | 5,0258 | 11040 | 1 | 0 |

Seed45: tất cả W đạt 2.457.600/2.457.600, không drop, walltime lần lượt 0,4643; 1,7808; 5,0405 s. Retry lần lượt 6408/7802/11217.
Seed46: tất cả đạt 2.457.600/2.457.600, không drop, walltime 0,4691; 1,8236; 5,0651 s. Retry 6125/8038/11380.
Mỗi seed và W ở 250ms đều không có MAC event overflow.

Seed44 tại 100ms: W1 nhận 1.797.130; W2 nhận 1.848.820; W4 nhận 1.936.576 origin-cell entries. W2 tăng khoảng 2,9%, W4 khoảng 7,8% số evidence đã đến trước hạn 100ms; đổi lại runtime W2 khoảng 3,9 lần và W4 khoảng 10,3 lần W1. Không dùng dấu hiệu đầu kỳ để suy ra AoI dài hạn tốt hơn.
Kết quả JSON raw: equal_100ms_seed44.json, equal_250ms_seed44/45/46.json, burst_100/200ms.json.

## 8. PDR cohort audit: finding quan trọng chưa được sửa

Source kernels/pdr_v251.py chỉ lưu một packet/source/time bucket 1 giây, đúng với giả định phát một packet mỗi giây của V251. Khi V305 W2/W4 phát >1 từ cùng source trong 1 giây, source bật cờ pdr_invalid=1 (fail-closed). Test_v305_pdr_bucket_limit.py đã tái hiện trên CPU/CUDA.

**Do đó tuyệt đối KHÔNG công bố V251 cohort PDR cho tải W2/W4 như một tỉ lệ hợp lệ.** Stats GCS unique là số DATA/cell thực nhận, không tự động có nghĩa PDR cohort hay độ trễ AoI theo cùng mẫu. Nếu paper cần so sánh W2/W4 theo PDR công bằng, phải làm version registry nhiều packet/nguồn/giây và đối chiếu packet ID, offered cohort, expiry rồi test GPU lại. Không nên tắt pdr_invalid hay âm thầm bỏ error.

## 9. Tự phản biện rủi ro và quyết định nghiên cứu

1. W1 là baseline có bằng chứng tương đương đường hồi quy V304; giữ default W1 để duy trì khả năng so sánh.
2. W2/W4 là ablation tùy chọn; cần tối ưu Warp selection kernel: hiện tại mỗi lần chọn evidence phải scan các in-flight snapshots, độ phức tạp tăng mạnh theo W và K, chi phí walltime cao trong backlog stress.
3. GCS ACK queue có thể đầy khiến E2E ACK bị mất; chính sách ứng dụng hiện còn timeout/late ACK. Kiểm tra queue saturation, loss/delay và AoI đa-hop là gate tiếp theo.
4. PDR cohort một offer/giây không hỗ trợ W2/W4 high-rate; yêu cầu sửa trước paper so sánh PDR.
5. UavNetSim original SimPy với peak-vs-overlap interference và hop TTL vẫn khác; không nhận strict UavNetSim parity.
6. Kết quả mạng tốt trong kênh tĩnh all-connected không dự đoán tự động môi trường có building/blackout chồng lấn. Chính sách chồng lấn phải được giữ, và stress dynamic multi-hop cần làm riêng.
7. Lịch trình full training MATD3/MASAC, 3+ train seeds/heldout seed và success/coverage/energy/false positive vẫn chưa chạy trong V305.

**Kết luận thực nghiệm tại V305:** GIỮ W=1 mặc định; W2/W4 triển khai và GPU test thành công nhưng không đủ bằng chứng thay baseline. Không tự động đổi cấu hình packet/reward/geometry. Không push GitHub trong task này.

## 10. Reproducible commands

Sandbox unit selected:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v305_e2e_window.py tests/test_v305_gpu_ack_e2e.py tests/test_v305_pdr_bucket_limit.py -k 'not cuda'

Vast GPU unit:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" /workspace/.venv-v280-audit/bin/python -m pytest -q tests/test_v305_e2e_window.py tests/test_v305_gpu_ack_e2e.py tests/test_v305_pdr_bucket_limit.py

Vast matched demand:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" /workspace/.venv-v280-audit/bin/python scripts/audits/v305_window_equal_demand.py --envs 1024 --seed 44 --steps 250 --tick-us 1000 --k 62 --output /tmp/v305_match_seed44.json

Vast original SimPy:
PYTHONPATH="$PWD:$PWD/research/zhang_xue/src" /workspace/.venv-v280-audit/bin/python scripts/gpu/v163_original_simpy_packet_event_probe.py --upstream /workspace/UavNetSim_V297_PIN_C2703F24 --case ack_loss_312 --output /tmp/v305_original_ackloss.json

CẤM diễn giải các gate PASS được chọn thành chứng nhận thành công hội tụ RL hoặc toàn bộ standards parity.
