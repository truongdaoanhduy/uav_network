# V278 — Thí nghiệm observation 553/353, FoV, mất thông tin pooling và obstacle map

**Nguồn:** fork an toàn từ V277 `15be310`, kịch bản V275/V276 **không thay đổi**. **Ngày:** 2026-12-06. **Ngôn ngữ:** kết quả đo (không phải giả định) được tách khỏi đề xuất và kết quả chưa xác minh.

## 1. Câu hỏi và thiết lập

- Người dùng muốn DS phát hiện target theo Zhang, UAV chỉ quét camera trong FoV h50m góc toàn phần90° → R50m, Pd=.90 Pf=.10; gửi evidence qua network/UAV relay đến GCS, GCS xác nhận với ngưỡng DS. Chỉ mượn ý tưởng blackout từ Xue, không sao chép AoI forgetting.
- V276/V277: 6 UAV, 40 target, 20 tòa nhà cao 110m, 7 blackout zones, 1km×1km, DS grid 20×20 (mỗi ô 50m×50m), GCS (0,0), H1000, MAC/PHY custom Warp mô phỏng theo UavNetSim. Actor V276 có 5×100 map + 53 extras=553, V277 thử bỏ 2×100 age+location → 353.
- Thử nghiệm geometry: 3 seed `44,45,46` × 64 env = 192 thế giới khác nhau; policy điều khiển chuyển động cố định và `destination=NO_SEND`, bước quan sát [1,5,25], ngăn sai lệch do dataset/learning. Đây **không phải** so sánh reward sau huấn luyện.
- Thuật toán A* ở phần 4 là **upper bound có sẵn bản đồ toàn bộ tòa nhà** để kiểm tra độ hữu ích tiềm năng của obstacle map. Không khẳng định UAV thật biết tọa độ các tòa nhà hoặc đã được trang bị LIDAR.

## 2. FoV có quan sát cả bản đồ không?

**Không.** Test trên 192 env ×6 UAV=1152 UAV-start, sensor trung bình chỉ cập nhật **2.5573 ô gốc** mỗi UAV ở step1 (1km² có 400 ô). Ở step25, policy mẫu đã bay, UAV biết trung bình **10.1840 ô gốc**, tức khoảng **2.55%** số ô 50m toàn map, không hề có oracle toàn bản đồ. GCS biết **0** ô trong probe do mọi UAV `NO_SEND`; HELLO/control packet vẫn có thể tồn tại, nhưng không làm GCS nhận DS evidence.

## 3. Nén DS 20×20 → Actor 10×10 mất gì?

Ở mỗi channel, `20×20` gộp `2×2` thành `10×10=100` feature:
- `m_T`: MAX trong 4 native cell.
- `m_F`: MIN trong 4 native cell.
- `m_Θ`: MEAN trong 4 native cell.
- `evidence_age`: MAX; `own_location`: MAX. Sau pooling, ba channel mT,mF,mΘ **không còn là BBA simplex**.

**Dựa trên các cell target ground-truth chỉ cho phân tích offline**, trung bình **5.6458 coarse blocks/scene** có hơn một target; trung bình **6.0885 target 50m cell/scene** không thể định danh riêng chỉ từ chỉ số coarse 100m. Đây là phân tích khả năng phân biệt vị trí ở *độ phân giải*, không có nghĩa 6 target bị GCS bỏ sót, vì GCS vẫn có native 20×20 ledger.

Sau 25 bước, **81.46%** các block coarse có ít nhất một ô đã quan sát nhưng chưa quan sát đủ cả 4 ô. Vì vậy 100m pooled map làm mờ trạng thái nhìn thấy của bốn ô 50m và chưa nên kết luận 10×10 là độ phân giải tối ưu.

Lưu ý `uint8` ground-truth không được trừ trực tiếp; trong lúc kiểm toán script đã phát hiện phép trừ unsigned gây underflow, sửa thành `astype(np.int32)` rồi chạy lại **cả ba seed** và thêm regression test. Các con số cuối lấy từ output sau fix.

## 4. Tòa nhà và obstacle map

**Actor hiện không có obstacle map trực tiếp**. Building geometry đang cấp cho sensor ray occlusion, safety shield và RF propagation. Trên 192 env, 20 building chiếm trung bình **20.896%** native 50m cell (đếm theo cell center); khoảng **40.198/100** coarse blocks chứa cả building và vùng trống → obstacle occupancy 10×10 bị coarse.

Probe giải tích cho thấy đường thẳng từ UAV 0 ban đầu đến (925,925) cắt ít nhất một tòa nhà trong **192/192** thế giới; A* với sơ đồ 20×20, 8 lân cận và clearance 7m tìm được đường trong **148/192** trường hợp (còn 44 không có đường theo *discrete graph*; không chứng minh không thể bay tới đích ở mức liên tục).

Điều khiển paired trong *actual Warp world*: chọn **148 trường hợp có A* path**, so sánh direct steering / waypoint A* cùng scene/seed, H1000 giữ nguyên, thực hiện 125 bước, 6 UAV với 5 UAV khác phát action zero và communication NO_SEND, safety shield vẫn bật.

| Thước đo trên 148 cảnh ghép cặp | Bay thẳng | A* có map prior |
|---|---:|---:|
| Tổng intervention của cả 6 UAV, trung bình mỗi cảnh | 25.9701 | 19.8942 |
| Giảm intervention | — | **23.40%** |
| Số cảnh UAV0 đến gần goal <75m | 76 | 78 |
| Cảnh điều khiển có final distance tốt hơn bên kia >1m | 48 | 35 |
| Final distance A* − direct trung bình | — | **+61.53m** (A* còn xa goal hơn) |

**Kết luận đúng:** biết trước vật cản giúp giảm tác động điều chỉnh shield trong pilot điều khiển đơn giản, nhưng A* có waypoint/động học ở đây **không thắng ổn định** về độ gần goal. Không dùng bảng này làm bằng chứng CNN/Actor obstacle map tốt hơn, vì nó không phải policy học và có 44 scene không có A* path.

## 5. Kích thước mô hình và FP32 replay

Kiểm tra bằng khởi tạo thật CanonicalContinuousMATD3 / MASAC, không phải đoán tham số. Replay dùng `compact_bytes` của project với R524288, E1024, `final_capacity=65536`, FP32, không phải training memory peak.

| Chiều actor | 553 | 353 |
|---|---:|---:|
| Critic concat local observations & 6 action(2D) | 3330 | 2130 |
| Tổng tham số MATD3 (bao gồm target modules) | 24,548,400 | 16,561,200 |
| Tổng tham số MASAC (bao gồm target modules) | 23,302,704 | 15,622,704 |
| FP32 compact replay (GiB) | 7.3603 | 4.7190 |
| Giảm replay | — | **2.6413 GiB** |

Số liệu không tính toàn bộ optimizer states, activations, network-world buffer và các allocator/fragmentation. V278 không làm thay đổi thuật toán hoặc reward.

## 6. Quyết định khuyến nghị trước full training

1. **Không xoá 553 baseline** và không tuyên bố 353 tốt hơn: V277 là opt-in và chi tiết DS native 20×20 vẫn được giữ. 353 chỉ loại channel age100 và own-location100 khỏi actor, không có so sánh học đủ 20K episodes.
2. **Không đưa “toàn bộ obstacle truth” trực tiếp vào Actor** nếu paper không công bố UAV biết sẵn map đô thị. Có thể thử *một trong hai* giả định: (a) pre-surveyed occupancy map; (b) cảm biến phát hiện vật cản/visibility-local và bộ nhớ map. Nên có ablation cho tình huống chưa biết map.
3. **Đừng quên vấn đề nén target 50m→100m:** thử multi-resolution CNN/encoder 20×20 native để giữ chi tiết, so sánh với flat-MLP 10×10; đây là thay đổi kiến trúc, phải báo cáo rõ trong paper.
4. Nếu chỉ mượn blackout từ Xue, channel `evidence age` không phải trực tiếp thời gian mất kết nối; nhưng loại nó có thể làm yếu tính POMDP/recency. Giữ trạng thái radio/route/queue/backlog và thử thêm một scalar outage-duration nếu được định nghĩa/đo thực sự trên UAV.
5. GCS chỉ xác nhận bằng DS evidence giao được; **MAC ACK/E2E ACK chỉ xác nhận nhận DATA**, không phải application verdict `TARGET_CONFIRMED`. Nếu muốn UAV biết kết luận của GCS cần packet mới và test, tránh oracle leak.

## 7. Test và mã chạy tái lập

Thí nghiệm chạy trên CPU thật, nguồn cố định tại `scripts/audits/v278_observation_geometry_probe.py`, `scripts/audits/v278_obstacle_navigation_rollout.py`, `scripts/audits/v278_model_replay_memory.py`; mọi JSON ghi trong `docs/V278_EVIDENCE/`. Unit tests riêng ở `tests/test_v278_observation_probes.py`. Kết quả CPU độc lập với CUDA.  Các lần GPU training cần ghi version Warp/Torch, GPU, train budget/seed, và so sánh eval cùng điều kiện; không gán kết quả không có thành PASS.

```bash
export PYTHONPATH=.:src:research/zhang_xue/src
python scripts/audits/v278_observation_geometry_probe.py --seed 44 --envs 64 --ticks 25 --output /tmp/v278_probe44.json
python scripts/audits/v278_obstacle_navigation_rollout.py --seed 44 --envs 64 --ticks 125 --output /tmp/v278_nav44.json
python scripts/audits/v278_model_replay_memory.py
python -m pytest -q tests/test_v278_observation_probes.py tests/test_v277_actor_observation_modes.py tests/test_v277_fov_gcs_evidence_contract.py
```

## 8. GPU pilot MASAC đầu vào 553 vs 353 (đã chạy, không phải full 20K training)

Đã đồng bộ đúng 3 file encoder/runner/evaluator từ V277 vào *fresh clone V276* trên Vast tại `/workspace/uav_v278_gpu_trial_20261206` (giữ branch V276/V277 gốc không sửa). RTX 3060 12GiB, PyTorch 2.7.1+cu126, NVIDIA Warp **1.18.0**, FP32, không AMP, TF32 tắt. Lần đầu với Warp1.9.0 bị CUDA 700 khi load kernel, sau đó đổi sang Warp1.18.0 và **MASAC 353 smoke đã PASS real gradients**. Như vậy GPU bằng chứng có cả lỗi và fix công cụ.

**Paired training design:** MASAC baseline, seed44, E32, 384 vector steps, 353 updates, learning_starts=1024 true transitions, batch256, replay16384 FP32, updates_per_step=1, H1000. Đánh giá cùng held-out seed10044 với 8 env, đủ 1000 bước, deterministic actor. Không có episode train hoàn tất trong 384 bước, do đó return train không dùng làm thước đo full mission.

| MASAC heldout (8 episodes) | full553 | ds_lean353 | Lean − Full |
|---|---:|---:|---:|
| GCS delivery (% tổng target) | 2.1875 | 8.1250 | +5.9375 điểm % |
| Team coverage (% map) | 5.0000 | 12.8125 | +7.8125 điểm % |
| GCS delivered coverage (%) | 5.0000 | 8.7813 | +3.7813 điểm % |
| Episode return trung bình | −22.6528 | +32.8913 | +55.5441 |
| False confirmed cells | 0 | 0 | = |
| Safety failures | 0/8 | 0/8 | = |
| Full40 success | 0/8 | 0/8 | = |
| Training elapsed (không tính biên dịch GPU ban đầu) | 77.250 s | 77.073 s | −0.177 s |

Theo 8 episode có cùng heldout seed và horizon, GCS delivery cao hơn ở 6, bằng ở 2, không thấp hơn ở episode nào. Paired bootstrap 20,000 resamples của **scene-level difference** cho chênh lệch GCS delivery có khoảng 95% [1.875,11.250] điểm %, nhưng **KHÔNG BAO GỒM sai số do training seed, lựa chọn hyperparameter hay overfitting**, nên không được tuyên bố 353 có hiệu quả tổng quát cao hơn. Full 20,000 episodes/B2048/U4/E1024/R524288 và multi-seed **chưa chạy**.

Nguồn số liệu đầy đủ: `docs/V278_EVIDENCE/v278_pilot_masac_full553_s44.json`, `.../v278_pilot_masac_ds_lean353_s44.json`, `docs/V278_EVIDENCE/V278_MASAC_S44_PAIRED_EVAL_STATS.json`.


## 9. GPU pilot MATD3 Hidden-BN seed 44 — cùng ngân sách

Cùng seed44, E32, 384 steps (353 learner updates), B256, U1, R16384, H1000, heldout8/seed10044. MATD3 dùng `--matd3-actor-hidden-bn` cho **cả hai** chế độ observation; đây là MATD3 Hidden-BN variant, không nên ghi là vanilla MATD3 không BN.

| Chỉ số | full553 | ds_lean353 | 353 − 553 |
|---|---:|---:|---:|
| GCS delivery (%) | 20.3125 | 30.6250 | +10.3125 pp |
| Team coverage (%) | 21.0313 | 26.4375 | +5.4062 pp |
| Return mean | −123.5182 | +34.2802 | +157.7984 |
| False confirmed cells mean | 0.1250 | 0 | −0.125 |
| Full40 successes | 0/8 | 0/8 | = |
| Safety failures | 0/8 | 0/8 | = |
| Elapsed excluding initial CUDA compilation | 66.688 s | 68.445 s | +1.757 s |

Đã đọc từng episode: delivery 353 tốt hơn 7/8, kém hơn 1/8; coverage tốt hơn 8/8. Scene-level paired bootstrap 95% cho chênh lệch GCS delivery seed44 khoảng [5.0,15.625] điểm phần trăm; **không đo được biến thiên giữa training seeds**. GCS và safety vẫn giữ nguyên simulator V276.

Nguồn: `docs/V278_EVIDENCE/v278_pilot_matd3_full553_s44.json`, `.../v278_pilot_matd3_ds_lean353_s44.json`, `.../V278_MATD3_S44_PAIRED_EVAL_STATS.json`.

## 10. MASAC seed 45 chứng minh tính không ổn định qua training seed

Thiết lập GPU giống seed44, chỉ đổi training seed từ 44→45 và heldout seed 10044→10045. Kết quả **đảo chiều**:

| MASAC seed45 (8 heldout scenes) | full553 | ds_lean353 |
|---|---:|---:|
| GCS delivery (%) | **10.3125** | 6.8750 |
| Team coverage (%) | **12.7812** | 8.8750 |
| Episode return mean | **+68.0512** | −22.1048 |
| False confirmed cells | 0 | 0 |
| Safety failure | 0/8 | 0/8 |
| Full40 success | 0/8 | 0/8 |

Chênh lệch lean−full của GCS delivery **−3.4375 điểm %**; paired bootstrap 8 scene có khoảng 95% [−7.1875,+0.625] điểm phần trăm; 1 cảnh lean tốt hơn, 5 cảnh full tốt hơn, 2 cảnh hòa. Đây không phải ước lượng bất biến theo training seed. **Kết luận riêng từ MASAC:** không đủ bằng chứng để xóa hẳn age100 và location100. Cần các thí nghiệm bỏ từng kênh một, nhiều training seeds, full 20K episodes.

Nguồn: `docs/V278_EVIDENCE/v278_pilot_masac_full553_s45.json`, `.../v278_pilot_masac_ds_lean353_s45.json`, `.../V278_MASAC_S45_PAIRED_EVAL_STATS.json`.

## 11. MATD3 Hidden-BN seed 45 và kết luận hai seed (pilot GPU hoàn tất)

Matd3 Hidden-BN seed45 với E32/B256/U1/R16384 FP32, steps384, learner updates353, heldout 8 scene/seed10045:

| MATD3 Hidden-BN seed45 | full553 | ds_lean353 |
|---|---:|---:|
| GCS delivery (%) | 5.3125 | **9.6875** |
| Team coverage (%) | 6.7188 | **11.5625** |
| Return mean | −325.7937 | **−259.8113** |
| False confirmed cells | 0 | 0 |
| Safety failure | 0/8 | 0/8 |
| Full40 success | 0/8 | 0/8 |

GCS delta lean−full +4.375 điểm %; lean tốt hơn 7/8 cảnh, hòa 1; paired scene bootstrap95 [2.500,6.250] điểm %. Không diễn giải đây là khoảng tin cậy theo training seed.

**Bảng tổng hợp 2 training seeds (không đủ suy ra hội tụ):**

| Thuật toán | Seed | GCS delivery 553 | GCS delivery 353 | Lean−Full |
|---|---:|---:|---:|---:|
| MASAC | 44 | 2.1875% | 8.1250% | +5.9375 pp |
| MASAC | 45 | 10.3125% | 6.8750% | −3.4375 pp |
| MATD3 Hidden-BN | 44 | 20.3125% | 30.6250% | +10.3125 pp |
| MATD3 Hidden-BN | 45 | 5.3125% | 9.6875% | +4.3750 pp |

**Kết luận thực nghiệm:** DS-lean353 **thắng cả hai MATD3 seed** trong pilot ngắn; **MASAC đảo chiều giữa hai seed**. Cả 8 biến thể seed×model×input đều 0/8 full40 success; không thể quyết định dùng 353 trong paper chỉ dựa kết quả này. Giữ `--actor-observation-mode full553` làm mặc định, `ds_lean353` để ablation, chưa xoá bất cứ kernel/simulator channel nào. Phép nén native20×20 xuống actor10×10 còn gây alias theo mục3; chưa thử chính sách CNN 20×20.

**Hạn chế thiết kế:** chỉ 353 gradient updates, B256/U1/E32 thay vì full Kaggle E1024/B2048/U4/R524288, không có policy convergence; chưa thử bỏ Age100 và Own-location100 **riêng rẽ**; không có learned obstacle occupancy feature. Muốn trả lời liệu 353 bản chất tốt hơn cần ít nhất nhiều training seed và ngân sách đủ dài cùng đánh giá ngoài tập, không dùng chung một seed cuối để chọn architecture và báo cáo final test.

**Nguồn:** `docs/V278_EVIDENCE/v278_pilot_matd3_full553_s45.json`, `.../v278_pilot_matd3_ds_lean353_s45.json`, `.../V278_MATD3_S45_PAIRED_EVAL_STATS.json`, `.../V278_MULTISEED_PILOT_SUMMARY.json`.
