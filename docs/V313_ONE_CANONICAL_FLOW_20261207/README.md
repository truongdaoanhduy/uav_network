> **Kiểm toán V314, 07/12/2026:** 27/27 thông số nguồn UavNetSim khớp; đã sửa HELLO DSDV, held-out PDR và reset/t0. **Không khẳng định SimPy–Warp hoàn toàn tương đương.** Xem docs/V314_UAVNETSIM_FINAL_CONFORMANCE_20261207/README.md.

# V313 — MỘT FULL FLOW CHÍNH THỨC (07/12/2026)

**Chỉ có một entrypoint cần chạy:** `scripts/gpu/train_fullflow.py`.

Không có CLI chọn Greedy/DSDV, Sionna/A2A, MAC, thuật toán RL, BatchNorm, payload DS, peer/data-mule, seed hoặc reward. Những thứ đó đều bị khóa bằng code và hash hai file YAML. Thay đổi các lựa chọn khoa học phải đặt tên phiên bản mới và chạy lại kiểm toán, không sửa âm thầm V313.

## 1. Dòng dữ liệu từ đầu đến cuối

Mã gốc UavNetSim (commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`)
→ `generate_v311_uavnetsim_source.py` kiểm SHA và xuất snapshot
→ NVIDIA Warp A2A LoS/NLoS + 802.11b CSMA/CA
→ DSDV (source-matched route selection/sequence/expiry, với các giới hạn nêu cuối tài liệu)
→ gói DATA mang bằng chứng Dempster–Shafer truyền đa hop tới GCS
→ cập nhật DS/AoI, reward Zhang, 95D local observation
→ FP32 CUDA compact replay
→ MATD3 vanilla cập nhật actor + twin critics
→ held-out evaluation có cấu hình **cùng DSDV/A2A** và seed riêng
→ JSON provenance + `.summary.json` dạng ngắn.

### Bảng quyết định dứt khoát

| Lớp | GIỮ / DÙNG CHÍNH | BỎ KHỎI FLOW CHÍNH |
|---|---|---|
| PHY | Analytic UavNetSim A2A: LoS free-space, urban NLoS | Sionna RT, rooftop knife-edge custom |
| Kênh | **Một kênh IEEE 802.11b 2,4 GHz**, 2 Mbps, 22 MHz | Đa kênh 1/6/11, channel hopping |
| MAC | UavNetSim CSMA/CA DCF; CW31, slot20µs, DIFS50µs, SIFS10µs, ACK120µs, ACK timeout180µs, retry5, SINR6dB, CCA−82dBm, TX0.1W, NF7dB, noise từ source | Pure ALOHA, TDMA, manual config nhân đôi |
| Routing | **DSDV** (destination seq + metric + neighbor expiry) | Greedy, custom HELLO path-vector, GRAD/OPAR/QGeo/QFANET/Q-Routing |
| Queue | **200 packet/radio** theo source UavNetSim | Legacy q64 |
| MAC RNG | GPU SplitMix64 deterministic stream, đúng endpoint UavNetSim | Python Random mỗi event trong GPU (không hỗ trợ Warp) |
| App traffic | **Chỉ gửi DATA DS về GCS** khi có dữ liệu/route; relay multi-hop theo DSDV | Peer dissemination ứng dụng, data-mule, learned communication |
| Bằng chứng & xác nhận | DS 8 byte/record, 12B app header, GCS E2E ACK watermark để dừng gửi lặp | UavNetSim 1024B Poisson payload; không hợp ứng dụng DS |
| HELLO | DSDV broadcast0.5s+jitter1–2ms; **giữ thêm 20B pose telemetry** cần cho actor95D | Bỏ HELLO-DV path-mask legacy |
| Bản đồ | 6 UAV+GCS, 1km×1km, 15 mục tiêu, 10 building3D, 3 blackout, cho phép blackout chồng building | Upstream default 10 drone/600m vì là MDP khác |
| Sensor/DS | Altitude50m, FOV bán kính50m, Pd0.9/Pf0.1, ngưỡng m(F)≥0.95 | Hệ belief Bayesian hoặc hỗn hợp |
| Di chuyển | Zhang force XY2, v_max50 m/s, a_max10 m/s², dt1s | Safety shield 66 candidate, velocity-target action |
| Reward | Zhang Eq27/28 + collision penalties Eq29–32, no shield | first_visit reward, baseline shield |
| Quan sát Actor | Zhang Eq26 footprint95D, peer state từ HELLO decode | Global DS-map 553D, mask oracle |
| Thuật toán | **MATD3** MLP 256–256 ReLU, twin critics, tanh action, no norm | MASAC, hybrid Gumbel, ActorBN/CriticBN/RMSNorm |
| Replay | **FP32 compact GPU**, cap **499.712** (cận dưới của 500K chia hết 1024), batch2048 | FP16 replay, dual tuples, shield action relabel |
| Lịch training | 1.024 world, tối đa20.000 vector steps, mục tiêu20.000 completed episodes; mỗi episode≤1.000 steps; seed44, uniform warmup4096 transitions, learning starts4096, 4 gradient updates/vector step | Cấu hình chạy nhiều variant để lựa |
| Đánh giá | **1.000 held-out worlds**, seed10044, sau train, **cùng DSDV/A2A** | Evaluation vô tình quay về q64/routing legacy |
| Checkpoint | Không lưu tự động (theo lựa chọn hiện tại) | Resume/frozen ckpt lệch MDP |

**Nguồn sự thật cho networking** là mã gốc UavNetSim qua snapshot `uavnetsim_borrowed_v311.py` được tạo/kiểm từ các file có SHA. Mission YAML **không chứa** bản sao TX power/noise/CCA/SINR; các số đó được inject vào tham số hiệu lực bởi V311.

**Phần mở rộng buộc giữ** vì không có dạng tương đương trong UavNetSim: DS, GCS, AoI, 12B app header, E2E watermark, 20B pose telemetry, blackout/3D geometry và sensor/reward Zhang. Những mục này không được ghi là đã sao chép từ source UavNetSim.

## 2. Chỉ cần đọc 3 file và một nút chạy

1. **`scripts/gpu/train_fullflow.py`**: quyết định khoa học/training cố định; build một lệnh trực tiếp đến runner, không đi xuyên chuỗi launcher V295→V312; check hash scenario/learner + original UavNetSim. Có duy nhất `--smoke` để test, `--output` để lưu, hai tùy chọn device không thay network.
2. **`research/zhang_xue/configs/production_uavnetsim_a2a_dsdv.yaml`**: chỉ 60 trường nhiệm vụ; bỏ các giá trị PHY/MAC trùng upstream; ghi thẳng reward hiệu lực.
3. **`configs/learners/production_matd3_v313.yaml`**: chỉ MATD3, không có MASAC.
4. **`research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py`** + `.../gpu/metrics_v313.py`: DSDV Warp và thống kê delivery qua episode (code lõi).

`scripts/gpu/run_v81_real_rollout.py` là **execution engine nội bộ** hiện vẫn có các cờ lịch sử vì các bài test và thí nghiệm cũ dùng chúng. **Không gọi nó trực tiếp** cho sản xuất V313. Các launcher V298/V309/V311/V312 và code Greedy còn trong kho để đối chứng/regression; không nằm trong đường chạy chính. Không xóa hay đổi các file đó vì sẽ phá reproducibility và import lịch sử; không phải các lựa chọn production nữa.

## 3. Duy nhất một lệnh chạy toàn flow (yêu cầu CUDA)

```bash
cd /home/aduy/Documents/NCKH/UAV_V278_OBS_ABLATION_20261206
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/gpu/train_fullflow.py --output /tmp/v313_matd3_dsdv_20k.json
```

Máy có GPU khác hoặc hai GPU có thể chỉ định `--world-device` và `--learner-device` (vị trí lưu state vật lý, KHÔNG thay thuật toán hay network).

Kiểm tra nhanh chính full flow, không train dài:

```bash
python scripts/gpu/train_fullflow.py --smoke --output /tmp/v313_smoke.json
```

Kết quả sinh các file:

- `v313_matd3_dsdv_20k.json`: full provenance và metrics nội bộ.
- `v313_matd3_dsdv_20k.effective.json`: SHA nguồn, world params hiệu lực.
- `v313_matd3_dsdv_20k.summary.json`: kết quả ngắn, duy nhất để đọc trước.

**Đầu vào phải là Git checkout có submodule UavNetSim pinned**: release ZIP bỏ `.git` cho nhẹ, nhưng V313 source guard cần lịch sử Git UavNetSim để xác minh byte gốc. Các file cũ lưu trong ZIP để chạy đúng dependencies, không phải biến thể production.

## 4. Kiểm chứng thực hiện, không chỉ kế hoạch

| Gate | Kết quả |
|---|---|
| Test source V313, scenario hash tamper, YAML chỉ MATD3, replay FP32 | PASS trên CPU/CUDA |
| Test per-world metrics qua selective auto reset | PASS CPU/CUDA |
| GCS multi-hop route qua DSDV, **peer app/mule off** | PASS CPU/CUDA |
| Source-based DSDV/Greedy differential + real SimPy/Warp packet timeline regression | PASS bộ kiểm chứng được chọn |
| CUDA selected full suite sau cleanup | **116 PASS**, bao gồm đánh giá held-out sau bản sửa |
| Sandbox broad CPU (trước thêm test held-out) | **159 PASS**, 29 skipped GPU-only, 1 historical freeze deselected |
| V313 64 env ×5 bước trên RTX3060 | integration_pass=true, **4 actual MATD3 updates**; JSON .summary sinh đúng |
| V313 1.024 env ×2 bước, FP32 499.712 replay slots | integration_pass=true, **0 learner updates do chỉ chạy 2 bước** |
| V313 held-out same source DSDV+A2A, seed10044 | 2world ×3steps trên CUDA, PASS (test kỹ thuật, KHÔNG phải final1000 đánh giá) |

**PDR:** V313 thêm cumulative counters qua GPU selective reset để tổng hợp *các episode hoàn tất*, khác các packet của episode đang chạy. Các gói chưa đến GCS khi reset được xem là không giao trong episode ấy; báo riêng censored. Khi bị lỗi cohort registry, kết quả PDR khoa học bị đánh INVALID. Kết quả 100% trong smoke test ngắn **không chứng minh PDR toàn epoch, throughput lâu dài hay tối ưu routing**.

## 5. Giới hạn khoa học bắt buộc công khai

- **Chưa chạy đủ 20.000 episodes**, chưa có kết quả convergence/Q1/A*, chưa có held-out 1.000 world sau full training.
- Không thể gọi là 100% UavNetSim SimPy bitwise parity: DSDV triggered update, một số receiver capture/order của sự kiện, Python Random vs SplitMix64 và custom packet app vẫn khác. Source DSDV semantics đã qua test hạn chế; exact whole-system equivalence chưa được chứng minh.
- **Sionna RT** không được dùng vì tính toán ray tracing nặng; đa kênh không được dùng để giữ kịch bản một kênh đồng nhất với suite đã kiểm. Đa kênh không đồng nghĩa Sionna.
- No-shield Zhang có thể xảy ra va chạm được **phạt trong reward**, không được quảng cáo là môi trường an toàn tuyệt đối. Smoke 1024world×2 bước từng có `safety_gate_pass=false`, cần phân tích trong nghiên cứu.
- Không bật data-mule app/PEER dissemination dù source routing DSDV vẫn relay DATA GCS theo nhiều hop.

## 6. Trạng thái bàn giao

Đã code trên Sandbox và kiểm CUDA trên Vast; Git HEAD gốc vẫn V305 với V306–V313 thay đổi trong working tree. **Không tự push GitHub, không chạy full training, không bật Vast mới.** File ZIP source-only bao gồm đúng bản code và bằng chứng, không có checkpoint/model nặng.
