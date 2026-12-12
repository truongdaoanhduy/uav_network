**Updated by V315:** DSDV independent purge/trigger/FIFO, MAC feed poll, and exact-vs-nonexact packet traces documented at docs/V315_UAVNETSIM_DSDV_EVENT_AND_MAC_TRACE_20261207/README.md. Previous numeric audit is not full event parity.

# V314 — Kiểm toán UavNetSim gốc ↔ Warp V313, 07/12/2026

**Kết luận:** Đã khớp 27/27 tham số và công thức source UavNetSim được lựa chọn. Regression CPU/CUDA có 134 PASS; CPU broad có 174 PASS. **KHÔNG thể khẳng định full SimPy–Warp parity**: DSDV, RNG, thời điểm lấy mẫu A2A và ứng dụng DS/GCS vẫn có các khác biệt được ghi rõ.

## 1. Khóa source, bằng chứng provenance

- Repository chính thức: https://github.com/Zihao-Felix-Zhou/UavNetSim
- Master HEAD GitHub, local source và Vast tại thời điểm kiểm tra: **c2703f24eb58cdb557a5f67ded5c7b0368a964ed**.
- 9 file nguồn PHY/MAC/DSDV có SHA256 khớp snapshot sinh tự động; contract DSDV kiểm 11 file original. third_party/UavNetSim chưa sửa.
- Generated snapshot và source gốc kiểm bằng scripts/gpu/generate_v311_uavnetsim_source.py --check.

## 2. Bảng đối chiếu source config ↔ effective Warp

| Trường | UavNetSim pinned | Warp effective | Kết quả |
|---|---:|---:|---|
| radio_transmission_power_w | 0.1 | 0.1 | PASS |
| thermal_noise_w | 4.38957709293155e-13 | 4.38957709293155e-13 | PASS |
| CCA_dbm | -82 | -82 | PASS |
| SINR_threshold_db | 6 | 6 | PASS |
| channel_frequency_hz_inferred_from_compiled_gain | 2400000000 | 2400000000 | PASS |
| noise_equivalent_bandwidth_hz | 22000000 | 22000000 | PASS |
| radio_bitrate_bps | 2000000 | 2000000 | PASS |
| queue_capacity | 200 | 200 | PASS |
| DCF_CWmin | 31 | 31 | PASS |
| DCF_DIFS_us | 50 | 50 | PASS |
| DCF_SIFS_us | 10 | 10 | PASS |
| DCF_slot_us | 20 | 20 | PASS |
| ACK_airtime_us | 120 | 120 | PASS |
| ACK_timeout_us | 180 | 180 | PASS |
| DATA_retries | 5 | 5 | PASS |
| packet_lifetime_us | 10000000 | 10000000 | PASS |
| HELLO_interval_us | 500000 | 500000 | PASS |
| HELLO_jitter_min_us | 1000 | 1000 | PASS |
| HELLO_jitter_max_us | 2000 | 2000 | PASS |
| routing_entry_lifetime_us | 2000000 | 2000000 | PASS |
| LoS_pathloss_exponent | 2 | 2 | PASS |
| NLoS_pathloss_exponent | 3 | 3 | PASS |
| A2A_reference_gain_1m | 9.88096121031849e-05 | 9.88096121031849e-05 | PASS |
| A2A_NLoS_excess_loss_linear | 0.0630957344480193 | 0.0630957344480193 | PASS |
| default_lower_headers_us | 232 | 232 | PASS |
| source_expected_hello_airtime_us | 360 | 360 | PASS |
| source_reset_tx_power_w | 0.1 | 0.100000001490116 | PASS |

Lưu ý: frequency 2,4 GHz được suy ra từ reference gain đã biên dịch vào Warp; bandwidth 22 MHz suy ra từ noise effective + thermal density + NF nguồn, không tự nhập 2 con số đó vào auditor. Nguồn gốc 0.1 W khi lưu vào GPU float32 thành 0.10000000149011612, là phép làm tròn IEEE754 đúng, không phải config mới.

A2A path-gain so trực tiếp với original phy/a2a.py: LoS tại 1,50,100,333,800m; NLoS tại 50,100,333,800m, PASS với sai số FP32. Test này chỉ so công thức suy hao chứ không kiểm mọi hình học Sionna/Airspace.

## 3. Các thay đổi đã thực hiện trong V314

1. **HELLO DSDV:** kernels/mac_v67.py lưu telemetry vị trí/vận tốc ở máy nhận sau PHY decode, đồng thời cập nhật route; trước đó route thành công nhưng actor cache là 0 và timestamp -1.
2. **PDR evaluation:** gpu/metrics_v313.py và scripts/gpu/episode_metrics_v87.py chốt số liệu của những held-out world kết thúc nhưng không reset. Không trộn completed với active; censored packet được thống kê riêng.
3. **Nguồn timer routing:** source generator đọc HELLO interval, jitter và route lifetime từ routing/dsdv/dsdv.py và routing/parameters.py, thay cho Greedy dù các con số mặc định đang trùng nhau.
4. **Thời điểm HELLO đầu:** DSDV gốc SimPy phát ngay t=0; Warp bỏ offset tự thêm 0..19,999us. Test chạy trực tiếp coroutine Dsdv original chứng thực t=0. Tại topo 3 nút, route multi-hop xuất hiện sau lần broadcast tiếp theo khi có collision, đã thay test bằng điều kiện hội tụ sau hai chu kỳ, không làm giả t=0.
5. **Reset TX:** kernels/reset_v67.py lấy tx_power_current từ generated source, không hard-code 0.1.
6. **Provenance:** thêm snapshot 100,000us/1m của source A2A cache vào module sinh, source hashes DSDV, báo cáo JSON kiểm config/công thức và các test so nguồn thật. Bỏ lời mô tả lạc hậu rằng HELLO path-vector tự chế còn là flow chính.

Không đổi YAML nhiệm vụ và learner; không đổi source UavNetSim nguyên bản.

## 4. Test và kết quả thực tế

| Phép thử | Kết quả |
|---|---|
| Source pin, SHA hashes và source generator | PASS |
| Numeric conformance | **27/27 PASS** |
| A2A original direct numerical oracle | **10 PASS** |
| DSDV source SimPy initial HELLO t=0 | PASS |
| MAC TTL/retry, DSDV next-hop, real 2-hop GCS, HELLO local telemetry, terminal PDR | CPU/CUDA PASS trong suite chọn lọc |
| Selected GPU CPU/CUDA + original SimPy/Warp timeline | **134 passed** trên RTX3060 |
| Broad CPU regression V298–V314 | **174 passed, 29 skipped CUDA-only, 1 historical frozen gate deselected** |
| 100x Solo critical self-audit selected gates | **4/4 PASS**, một AI tự đánh giá, không độc lập |
| MATD3 CUDA canonical smoke | **64 env × 5 steps, 4 learner updates, PASS** |
| 1024 concurrent CUDA worlds + FP32 replay499712 | **2-step integration PASS**, không có updates do smoke ngắn |
| V313 held-out train–eval same network + completed PDR | CPU/CUDA tests PASS; final 1000-world evaluation chưa chạy |

## 5. Những điểm còn KHÔNG GIỐNG nguyên bản (đã truy vết source)

| Phần | UavNetSim nguyên bản | Warp production | Trạng thái |
|---|---|---|---|
| DSDV protocol | Periodic HELLO, purge 0.5s, immediate triggered flood khi mất link, check_waiting_list 0.6s | Periodic HELLO + route poisoning, hàng đợi Warp; thiếu exact immediate flood/waiting-list/SimPy scheduling | **Chưa tương đương đầy đủ** |
| A2A refresh | Recompute cache mỗi >=100ms hoặc chuyển động >=1m | Position/sample-and-hold theo 1 giây nhiệm vụ | **Khác thời gian lấy mẫu** |
| LoS geometry | Shapely polygons/height/terrain từ Airspace.has_line_of_sight | 3D rectangles và blackout của kịch bản UAV | **Hình học mở rộng riêng** |
| PHY/MAC events | SimPy channel interference/polling, ACK, CSMA/CA | Warp receiver-lock/capture DES | **Bounded tests PASS, chưa chứng minh mọi trace** |
| Random stream | random.Random Python theo drone | SplitMix64 GPU | **Không bit-identical** |
| HELLO packet | 90B DSDV HELLO source | **110B**: 90B + 20B pose telemetry cần cho Actor95D | **Mở rộng chủ đích** |
| DATA/GCS ACK | Generic DATA + hop ACK | 12B DS app header + 8B/entry, GCS belief fusion và E2E watermark | **Mở rộng chủ đích** |
| Defaults | Greedy + online Sionna RT (mặc định upstream) | DSDV + analytic A2A (hai module thật có sẵn trong UavNetSim) | **Lựa chọn chủ đích** |
| Sionna RT/đa kênh | Có thể chọn | Không dùng trong production; 1 kênh 802.11b | **Bỏ chủ đích** |

Cờ full_simpy_warp_equivalence trong audit JSON luôn là false. Đúng 25 giá trị số không chứng minh mọi hành vi mạng trùng nhau.

## 6. Dọn flow — cái nào bỏ, cái nào giữ

**Một đường chạy:** scripts/gpu/train_fullflow.py → DSDV + official A2A + CSMA/CA 1 kênh + custom DS/GCS + MATD3 FP32.

Đã bỏ khỏi đường chạy production: Greedy, custom HELLO-DV path-vector, Sionna RT, multi-channel, học chọn liên lạc, PEER application dissemination, data mule, MASAC, BN variations, và các khai báo TX/noise/CCA trùng ở YAML mission. Đã bỏ startup offset không thuộc nguồn và mô tả path-vector lạc hậu.

**Không xóa vật lý những file lịch sử** Greedy/legacy launcher/test V298–V312, vì test differential còn import chúng để đối chứng và phục hồi kết quả nghiên cứu. Chúng không được bật trong production; xóa làm mất evidence và có thể phá tests.

**Giữ bắt buộc là extension bài toán riêng:** DS/GCS/AoI, 3D buildings, blackout overlap, Zhang sensor/reward/motion, telemetry20B và GCS E2E ACK.

## 7. Reproduce

Từ root project:

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
    python scripts/gpu/generate_v311_uavnetsim_source.py --check
    python scripts/gpu/audit_v314_uavnetsim_conformance.py --output docs/V314_UAVNETSIM_FINAL_CONFORMANCE_20261207/evidence/source_config_numeric_audit.json
    python -m pytest -q tests/test_v314_uavnetsim_last_mile.py tests/test_v314_a2a_source_numeric.py tests/test_v308_upstream_simpy_timeline_parity.py
    python scripts/gpu/train_fullflow.py --smoke --output /tmp/v314_smoke.json

**Không được coi là đã sẵn sàng chứng nhận paper chỉ với smoke tests.** Nếu tiêu chí là từng packet-event giống UavNetSim, cần tiếp tục port DSDV triggered flooding/waiting-list và kiểm đối chứng event-level cả network khi topology thay đổi. Sau đó mới kiểm performance 1000-step và full 20k episodes. GitHub người dùng chưa push.
