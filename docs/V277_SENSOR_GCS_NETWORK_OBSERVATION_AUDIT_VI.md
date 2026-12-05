# V277 — Gói bằng chứng FoV / GCS / network, kiểm toán observation 553 và ablation 353

**Thời điểm:** 2026-12-06. **Nguồn gốc:** branch V276 `e506225`, V275 scenario YAML *giữ nguyên*. **Phương pháp:** source inspection, kiểm thử thật trên Sandbox CPU; **SELF-REVIEW**, không phải kiểm toán độc lập và KHÔNG PHẢI training đầy đủ.

## 1. Các bất biến đề bài

- UAV=6, GCS cố định (0,0,0), UAV bay ở z=50 m, FoV toàn phần 90° (`half_angle=45°`) nên bán kính mặt đất 50 m. Điều kiện cảm biến: tâm cell nằm trong hình tròn 50m **và** tia nhìn mặt đất không bị building che chắn. Không có quan sát oracle bên ngoài FoV.
- Một lần quét cell hợp lệ tạo kết quả nhị phân với `P(detect|target)=0.9` và `P(detect|empty)=0.1`; liên tục quét lại tạo thêm quan sát, không tự động xác nhận target sau 1 tick.
- Evidence của mỗi UAV nằm trong `ledger[receiver,origin,cell]`; GCS có receiver riêng (ID 6). Chỉ packet DATA đã được giải mã/giao đến GCS mới làm thay đổi GCS ledger. GCS tính DS trên ledger của chính mình và kiểm tra `m(T)>=0.90, m(unknown)<=0.20` để chấp nhận ứng viên. `truth` chỉ được dùng để phân loại TP/FP và reward trong simulator, không dùng để ra điều kiện chấp nhận DS.
- Chỉ blackout của Xue được mượn làm ý tưởng (vùng radio bị cấm); **không tái lập nguyên paper Xue**. `ds_aoi_eta=0`: evidence của target tĩnh không bị phạt tuổi theo hàm exponential của Xue.
- Có định tuyến nhiều hop UAV→UAV→...→GCS theo HELLO-DV hiện tại. `enable_peer_dissemination=false` chỉ tắt tính năng chia sẻ DS ngang UAV khác ngoài chuyển tiếp DATA về GCS; `enable_data_mule_forwarding=false` cũng tắt cơ chế giữ và chuyển tiếp DS peer theo mô hình riêng. **Không được gọi chúng là đã bật.**

Đối chiếu: `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:238–333, 380–456`, `.../gpu/kernels/mac_v67.py:255–339`, `.../gpu/kernels/phy_v67.py:20–230`; YAML `research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml`.

## 2. Sơ đồ dữ liệu thực tế

```
truth (simulator, không lộ ra actor) -> sensor trong FoV 50m
                                            |
                                         Pd/Pf RNG
                                            |
                                 ledger cục bộ UAV (origin)
                                   /                  \
                           Actor obs tư hữu       Packet DATA
                           (lịch sử local)            |
                                                   MAC (CCA/backoff/retry)
                                                      |
                                          PHY SINR/roof/blackout/interference
                                                      |
                                         direct GCS hoặc relay nhiều hop
                                                      |
                                           GCS nhận DATA -> ledger GCS
                                                      |
                                           DS fusion -> m(T), m(unknown)
                                                      |
                                           ngưỡng -> candidate confirm
                                                      |
                                  truth chỉ đối chiếu khi ghi TP/FP/reward
```

**Lưu ý cần làm rõ trong paper:** MAC ACK và E2E ACK xác nhận **đã nhận gói tin**, KHÔNG phải thông điệp GCS *đồng ý target*. Hiện code ghi GCS candidate cục bộ ở simulator, **chưa có gói application-level TARGET_CONFIRMED/TARGET_REJECTED trả ngược về UAV**; muốn UAV nhận biết xác nhận của GCS qua mạng cần một mô hình packet/feedback riêng và tests (chưa làm V277). Tuyệt đối không dùng `gcs_tp`/`gcs_fp` làm actor feature trực tiếp vì chúng dựa trên truth dùng để đánh giá.

## 3. Những gì Actor nhận

**V276 553:** 14 telemetry (`x,y,vx,vy,SOC,own_radio,queue,gcs_dx,gcs_dy,dist_to_GCS,gcs_route,dirty_gcs,ack_watermark,route_count`) + 5 map 10×10 (`mT,mF,mUnknown,evidence_age,own_location`) + 35 peer HELLO (5 peers×7 fields) + 1 saved GCS distance + 3 send-mask. 20×20 *world map* không đưa trực tiếp vào Actor; 5 kênh ở đây là tóm tắt 2×2 theo vị trí. `obs[9]` được ghi đè `alive`, còn `distance` gốc chuyển xuống index 549.

**V277 353:** giữ telemetry14, DS mT/mF/mUnknown (300), 35 HELLO, saved distance1 và mask3; bỏ riêng **100 evidence age** (`orig[314:414]`) và **100 one-hot own-location** (`orig[414:514]`) khỏi đầu vào Actor. Không xóa chúng khỏi raw observation, không thay DS/PHY/MAC/sensor hoặc reward. Đây là thí nghiệm, không tuyên bố 353 tốt hơn. Căn cứ: AoI age theo cell không đồng nghĩa blackout duration, và vị trí của UAV đã có ở telemetry XY; tuy nhiên one-hot có thể hỗ trợ MLP với bản đồ phẳng nên cần ablation.

| Đặc trưng | 553? | 353? | Tác dụng, giới hạn |
|---|---|---|---|
| x,y,vx,vy | Có | Có | Vị trí/tốc độ hiện tại, dự báo chuyển động |
| SOC, alive, radio | Có | Có | Pin và khả năng phát/sống, không mô tả hình dạng toàn vùng blackout |
| Queue, dirty, ACK watermark | Có | Có | Backlog/công việc truyền và xác nhận receipt, không là GCS target-verification feedback |
| GCS relative delta, distance, route | Có | Có | Hỗ trợ quay về vùng kết nối / tìm đường GCS; distance là đặc trưng dư suy ra từ dx/dy nhưng giữ để không đổi ABI |
| DS mT / mF / mUnknown (3×100) | Có | Có | Bộ nhớ trạng thái DS private per UAV; semantic pooling là **features** không phải DS BBA simplex |
| Evidence age (100) | Có | Không | Độ cũ cell; **không** phải tuổi blackout; `eta=0` không DS forget |
| One-hot position (100) | Có | Không | Tương ứng ô 10×10 từ XY; giúp MLP định vị tương đối với DS map |
| 5 HELLO peer×7 (35) | Có | Có | Thông tin vị trí/vận tốc tương đối và độ cũ *nhận qua radio*, không oracle |
| 3 compact send masks | Có | Có | `0=NO_SEND`, `1=GCS`, `2=PEER`. Trong config mặc định, PEER sharing tắt, nhưng 3-dim mask được giữ để tương thích heuristic |

**Số chiều Critic (joint input):** `6×553 + 6×2 = 3330` trước, `6×353 + 6×2 = 2130` sau. **Action động học:** 2 XY; lựa chọn gửi là heuristic ngoài Actor ở canonical continuous MATD3/MASAC, không phải action học.

## 4. So sánh nguyên tắc khoa học nguồn

- **Zhang, IEEE TIV 2024**, DOI https://doi.org/10.1109/TIV.2024.3352581: Equation (26) observation tại ô hiện tại + trạng thái động học + khoảng cách UAV + vùng cấm; DS mô tả không cần Actor flatten full map; kiến trúc điều khiển hai trục. PDF người dùng tải, tr. 6–8.
- **Xue et al., Electronics 2026**, DOI https://doi.org/10.3390/electronics15091875: Equation (20) Actor có tensor 6 map DS3 + blackout + location + freshness; Equation (8) freshness tăng trong blackout. **V277 chỉ dùng ý tưởng vùng no-network, không sử dụng chung observation/reward/temporal discount**.
- **UavNetSim-v1**: https://github.com/Zihao-Felix-Zhou/UavNetSim và https://arxiv.org/abs/2507.09852; lớp network/MAC/PHY/mobility/energy. Bản GPU Warp đang dùng **surrogate custom** nên phải ghi "UavNetSim-inspired", không được tuyên bố chạy UavNetSim nguyên bản.
- **ITU-R P.526-16 (2025)**, https://www.itu.int/rec/R-REC-P.526-16-202511-I/en: chuẩn diffraction; rooftop knife-edge hiện là approximation, không phải urban ray tracing hoàn chỉnh.
- **3GPP TR 36.777**, https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=3231: đo/chuẩn hóa kênh UAV cellular; **không thay thế vô điều kiện** cho 802.11 ad-hoc FANET.
- **IEEE/Elsevier network research:** https://www.sciencedirect.com/science/article/pii/S2214209624000561 (SINR reliability gồm path loss / shadowing / multipath / interference). Chỉ trích dẫn cho taxonomy, chưa suy ra một bộ số liệu hiệu chuẩn cụ thể ở 50m.

## 5. Checklist mạng: đã có và giới hạn

| Tầng/hành vi | V276 hiện thực | Điều chưa được chứng minh / chưa có |
|---|---|---|
| Sensor | FoV 50m, half-angle45, ray occlusion building, independent Pd=.9 Pf=.1, revisits/DS | Real camera FoV footprint hình học liên tục, calibration Pd/Pf theo góc nhìn/ánh sáng |
| PHY | 2.4GHz FSPL, 0.1W, noise, SINR dưới giao thoa, rooftop 3D diffraction approximation, blackout endpoints | Frequency-selective fading, lognormal shadowing, random fast fading, Doppler, multipath/ray-tracing, measured antenna gain |
| MAC | 802.11 DCF-like CCA/backoff/CW, TX overlap/collision/ACK/retry, queue limit, per-packet timing | Chưa chứng minh tuân thủ toàn bộ chuẩn IEEE 802.11/PHY BER/PER/MCS, multi-channel interference |
| Routing | HELLO-based custom distance vector, route expiry, peer relaying of end-to-end DATA to GCS | Không được gọi là DSDV y hệt UavNetSim; routing protocol AODV/OPAR/Q-routing chưa bật |
| Transport/app | Mỗi origin cập nhật evidence counts, dirty destination, DATA batching, E2E receipt ACK, TTL, GCS ledger; delivery AoI | Chưa có application-level GCS target-verdict reply; chưa có authentication/security, congestion-control end-to-end đầy đủ |
| Blackout | 7 vùng tròn 100–140m: loss of radio tại endpoints, nhưng cảm biến vẫn hoạt động | Shadow/intermittent partial blackout, spatial-stochastic obstruction/time correlation chưa hiệu chuẩn |
| Relay/share | HELLO-DV multi-hop forwarding tới GCS; peer dissemination và mule OFF theo scenario | Nếu muốn UAV trực tiếp *hợp nhất DS từ UAV khác* cần bật lại và thí nghiệm riêng; đừng nhầm với forwarding |

**Không nên "bật tất cả"**: ALOHA và CSMA/CA là lựa chọn thay nhau; nhiều channel PHY cũng là lựa chọn scenario; 3GPP LTE và 802.11 DCF không phải một stack đồng nhất. Chạy từng profile vật lý có đầy đủ parameter provenance + test parity CPU/Warp + ablation, sau đó mới so sánh learned policy.

## 6. Đã sửa / đã test / chưa test

- **Source thay đổi:** `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py`, `scripts/gpu/run_v81_real_rollout.py`, `scripts/gpu/episode_metrics_v87.py`; thêm test `tests/test_v277_actor_observation_modes.py`, `tests/test_v277_fov_gcs_evidence_contract.py` và `tests/test_v277_cpu_learner_smoke.py`.
- **Mặc định** `--actor-observation-mode full553` không thay đổi V275/V276; opt-in `--actor-observation-mode ds_lean353` chỉ thay input Actor/Critic, Replay và Evaluation theo cùng kích thước. Chế độ 353 chỉ hỗ trợ canonical_continuous; resume của learner compact bị từ chối để tránh nạp nhầm checkpoint 553.
- **Bằng chứng CPU:** 53 passed, 11 skipped trong tập regression (`tests/test_v277_actor_observation_modes.py`, `test_v275_h1000_release_contract.py`, `test_v267_sensor_fov_formula.py`, `test_v248_network_aoi_phy.py`, `test_v250_network_window_aoi.py`, `test_v250_safe_mission_completion.py` và `test_v277_fov_gcs_evidence_contract.py`); 353 CPU `env=1, steps=2` MASAC và MATD3 Hidden-BN PASS với held-out `1env×3steps`. Thêm hai CPU smoke E2×3 bước có `learning_updates_executed=true` cho MASAC và MATD3 Hidden-BN; bản `full553` vẫn PASS.
- **NOT RUN:** GPU Warp parity, E1024 rollout, dual T4, full20k episodes, proof of generalization/accuracy with lean input, benchmarking PHY vs Sionna/field data, semantic GCS reply. Không được biến PASS ở smoke thành kết luận thắng 553.

## 7. Lệnh thử local (CPU smoke, không train dài)

```bash
PYTHONPATH=.:src:research/zhang_xue/src python scripts/gpu/run_v81_real_rollout.py \
  --algorithm masac --baseline-mode canonical_continuous --replay-action-mode raw \
  --actor-observation-mode ds_lean353 --allow-experimental-physics \
  --scenario research/zhang_xue/configs/scenario_v275_energy220k_h1000_h50_a45_b20_t40_rooftop.yaml \
  --learner-config configs/learners/v85_canonical_matd3_masac_baseline.yaml \
  --world-device cpu --learner-device cpu --envs 1 --steps 2 \
  --batch-size 2 --learning-starts 10 --replay-capacity 16 --updates-per-step 1 \
  --allow-no-updates --output /tmp/v277_demo.json
```

**Khuyến cáo khoa học:** Chạy paired same seeds 553 và 353 với train–eval–test thực tế; báo cáo TP/FP nhận tại GCS (không chỉ UAV phát hiện), delivery %, AoI, coverage, energy, train wall-clock và loss gradient. Chỉ sau đó quyết định giữ 353.
