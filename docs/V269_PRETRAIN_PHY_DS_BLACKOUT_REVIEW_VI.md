# V269 — Audit trước huấn luyện: rooftop diffraction, DS provenance, blackout, MAC V264

**Ngày 2026-12-05.** Nguồn chính: git branch `experiment/v269-phy-ds-blackout-pretrain-20261205`, phát sinh từ **V268 (`d9f77f0`)**. Đợt này **không chạy MATD3/MASAC training**; giữ nguyên kịch bản vật lý, thuật toán, số targets, radio và reward của V267. Không có subagent/reviewer độc lập. Bảo đảm tuyệt đối “không còn lỗi” không thể suy ra từ kiểm thử hữu hạn.

## 1. Quyết định trước training

| Thành phần | Có evidence từ paper? | Source hiện tại | Quyết định và giới hạn |
|---|---|---|---|
| Rooftop diffraction | ITU-R P.526-16 §4.1, các mô hình knife-edge; một bài Sensors 2026 dùng dominant single-edge. | `roof_diffraction_v250.py`, `phy_v67.py`, `rooftop_knife_edge`: tính entry/exit roof-edge rồi **max** theo edge và building. | **GIỮ làm mô hình giả định baseline có công thức rõ**, chưa hiệu chuẩn, không tuyên bố ITU multi-edge accurate. Thử ablation PHY nhưng không đổi learner baseline mà không nêu rõ. |
| DS `sum` origin-aware | Zhang et al., *Drones* 2024, Eq16: `sum_q max(N_iq,N_jq)` cho từng nguồn q. | `ledger[receiver,origin,cell]`, `max` khi nhận các bản sao cùng nguồn, rồi **sum** qua origin. | **GIỮ `sum`**, KHÔNG chuyển `zhang_max` toàn cục vì mất bằng chứng độc lập. Test GPU cho duplicate seq, relay, stale gen, origin độc lập đạt. |
| Blackout | *Electronics* 2026 (Xue et al.) trình bày không gian mất khả năng truy cập mạng theo vị trí UAV, không phải mô phỏng jammer toàn tuyến. | `phy_v67`: gain=0 nếu **ít nhất một endpoint** trong vòng tròn; đường truyền giữa hai endpoint ở ngoài dù cắt vùng vẫn được xử lý PHY/obstacle bình thường. | **GIỮ mô hình radio blackspot/coverage outage**; tuyệt đối **không gọi đây là jammer RF**. Nếu nghiên cứu jammer phải thêm noise/interference power tại receiver qua SINR và kịch bản riêng. |
| Network V264 | IEEE TVT 2024 nghiên cứu connectivity và relay UAV search; không định nghĩa protocol chính xác của repo. | `_handle_hello_v67`, `_deliver_e2e_ack_v67`, dedup 16-sequence/window, per-origin ledger, 10s packet TTL. | **GIỮ** V264 guard; kiểm tra CUDA thật ACK nhầm đích/HELLO loop, packet idempotence. Chưa chứng minh định lý routing hoặc PDR thực địa. |

### Tài liệu gốc, tách rõ độ mạnh của bằng chứng

1. ITU-R P.526-16 (11/2025): https://www.itu.int/rec/R-REC-P.526-16-202511-I/en . Đây là **recommendation kỹ thuật**, KHÔNG phải paper Q1 hay hội nghị CORE A*. §4.1 Eq31 dùng `J(v)=6.9 + 20 log10(sqrt((v-0.1)^2+1)+v-0.1)` khi `v > -0.78`, với v Fresnel. Source V269 tính cùng biểu thức và kiểm thử `v=-1,0,1`.
2. Zhu et al., *IEEE Transactions on Antennas and Propagation* 70, 5784–5794 (2022), “Geometry-Based Stochastic Line-of-Sight Probability Model for A2G Channels Under Urban Scenarios”; thuộc nhóm Q1 theo SJR (kiểm tra theo năm công bố/xếp hạng): https://www.scimagojr.com/journalsearch.php?q=17337&tip=sid ; bản ghi https://consensus.app/papers/zhu-bai-geometrybased-stochastic-lineofsight-probability/w:f75af730-3385-47b5-bebc-2b321a7441aa/ . Có xây dựng LoS dựa tần số, phân bố building; **không cung cấp phép hiệu chuẩn cho riêng scene này**.
3. “Impact of urban environments on FANET communication: A comparative study of propagation models”, *Ad Hoc Networks* **volume 168 (2025), DOI registered 2024**, https://doi.org/10.1016/j.adhoc.2024.103695 . Q1 SJR 2025: https://www.scimagojr.com/journalsearch.php?q=26799&tip=sid . Bằng chứng cần ablation, không phải chỉ định luôn roof model tốt nhất.
4. “A Resilient Cloud–Edge Digital Twin Framework for Urban UAV Logistics Under 3D Blockages and ADS-B Signal Anomalies”, *Sensors* 2026, https://doi.org/10.3390/s26123778 . Có dominant-roof single-edge `max_m J(v_m)` gần với lựa chọn của repo. **Chưa xác nhận riêng quartile 2025/2026** của bài; không đồng nghĩa chính xác vật lý của hai mép mái nhà.
5. Yanmaz et al., “Dynamic Multi-UAV Path Planning for Multi-Target Search and Connectivity”, *IEEE Transactions on Vehicular Technology*, 73(7), 10516–10528 (2024), https://doi.org/10.1109/TVT.2024.3363840 . Q1 SJR 2025: https://www.scimagojr.com/journalsearch.php?q=17393&tip=sid . Phân biệt search UAV và relay UAV; repo hiện 6 search UAV, HELLO-DV multi-hop nhưng peer dissemination/mule off; **không mặc định tái hiện kiến trúc relay chuyên dụng của paper**.
6. “Multiple Unmanned Aerial Vehicle Reconnaissance and Search with Limited Communication Range Using Semantic Episodic Memory in Reinforcement Learning”, *Drones* 2024, https://doi.org/10.3390/drones8080393 . Source Eq16 `N_i=sum_q max(N_iq,N_jq)` cho provenance. Không dùng tên `zhang_max` ở code để biện minh cho việc chỉ lấy `max_q N_q` qua các nguồn.
7. “AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints”, *Electronics* 2026, https://doi.org/10.3390/electronics15091875 . Trong paper có vùng bất khả truy cập truyền thông `Phi(r)=0` tại vị trí; không chứng minh PDR khi đường ray giao vòng tròn blackout. Ở source V269 hiện **không** dùng AoI discount (`ds_aoi_eta=0`) vì static targets.

## 2. So khớp công thức và rủi ro rooftop

`lambda = c/(2.4e9) ≈ 0.12491m`. Cho roof edge có độ cao vượt đường LOS `h`, source tính `v=h*sqrt(2(d1+d2)/(lambda*d1*d2))`; đơn vị mét. Với v>-0.78, `J(v)` trùng biểu thức Eq31 ITU nêu trên. Trường hợp v≤−0.78 cho loss0. `G0_1M=(lambda/4π)^2` và `channel_gain=G0_1M / d3d² * 10^(−L_diffract/10)`.

**Quan trọng:** Source `roof_loss_rect_db` lấy `max` của 2 biên mái và `phy_v67` lấy `max` qua 20 building; đó là **dominant-roof approximation**, không phải thuật toán nhiều cạnh đầy đủ Deygout/Bullington, không có hiệu chuẩn multipath, reflection, antenna gain pattern hoặc fading. Không có cơ sở khẳng định chính xác cho h=50m dưới mái110m. Nếu cần mô phỏng chuẩn hơn phải thiết kế profile ray và kiểm chứng cùng hardware, không sửa bằng việc tăng giảm `rf_per_building_loss_db`. Scalar **12 dB không có tác dụng khi mode `rooftop_knife_edge`**, chỉ có tác dụng mode `multi_obstacle`.

### GPU ablation cùng map / tọa độ, không phải PDR

RTX3060 12GB, Warp1.18, **512 worlds seed44**, sau reset randomize **vị trí UAV hợp lệ ngoài building** giống hệt nhau khi chuyển 3 PHY modes. 7 blackouts radius100–140m, GCS fixed(0,0). Tính `SNR_ideal = 0.1 W * gain / noise` khi **một sender** đơn lẻ, cắt ngưỡng6dB; KHÔNG phải PDR/802.11 dưới nhiễu và tải thực tế.

| Metric | binary_nlos | multi_obstacle (12dB / building) | rooftop dominant |
|---|---:|---:|---:|
| A2A: endpoint blackout | 51.37% | 51.37% | 51.37% |
| A2A: isolated SNR≥6dB / total pair | 10.64% | 21.55% | 10.64% |
| UAV–GCS: endpoint blackout | 30.66% | 30.66% | 30.66% |
| UAV–GCS: isolated SNR≥6dB / total pair | 21.29% | 26.11% | 21.29% |
| UAV–GCS: median positive gain | −138.42dB | −111.59dB | −139.68dB |

Rooftop so với multi_obstacle cho UAV–GCS: paired gain difference q10/median/q90 = **−30.39 / −7.87 / 0 dB**; 67.84% positive-link pairs thay đổi quá3dB. Đây là bằng chứng **PHY mode materially changes task difficulty**, không phải mode nào “đúng vật lý hơn”. Không thay baseline trước khi có thực địa hoặc yêu cầu ablation khoa học.

## 3. Blackout là gì, nên làm gì?

Source active **node-based no-service**: tất cả TX/RX links của UAV ở trong zone mất, nhưng UAV **vẫn bay và vẫn chụp**, bộ đếm evidence local vẫn tăng. Khi ra khỏi vùng, dữ liệu vẫn có thể đến GCS nếu có route và TTL/pending hợp lệ. Đây không phải loại nhiễu RF tạo ra SINR theo vị trí jammer và anten; một đoạn đường thẳng giữa hai node ngoài zone dù xuyên qua zone **không tự bị chặn**. Test CPU+CUDA xác nhận chính xác.

Với E1024 reset seed44, GCS nằm trong blackout **0/1024 worlds** và 6 UAV spawn nằm trong blackout **0/6144 lần**, trung bình **12.771/40 targets nằm trong blackout** (median13; khoảng 5–95%=8–18). Vậy đây là thách thức upload/delivery đúng nghĩa, **không phải target invisible**. Quyết định: **GIỮ node-blackout** cho V267/V269. Nếu muốn nghiên cứu jammer thực, cần một **ablation riêng** với jammer x/y, P_j, channel jammer→receiver, noise+interference, MAC/SINR thay đổi và nhãn kết quả riêng. Tuyệt đối không dùng test “segment crosses circle => packet zero” rồi gọi là mô hình vật lý jamming chính xác.

## 4. DS sum / max và network V264

Bộ đếm `ledger_pos/neg[e, receiver, origin, cell]` giữ provenance; người gửi/retransmitter có thể khác UAV gốc. GCS, khi nhận DATA, dùng dedup theo `(receiver, app source, seq)` và chỉ thay snapshot cùng origin khi có generation mới hơn (`aoi_ewma_end_to_end` transport mode). Ở mission static raw count, sensing viết raw uint16 không decay; network transport `aoi_ewma=True` ở đây là **fresh-generation replacement**, không có nhân dữ liệu theo /256 trong đường sensing mission. Dữ liệu đến muộn không ghi đè snapshot mới hơn, nhờ đó replay cùng nguồn không nhân DS count. Chú ý dedup buffer chỉ giữ16 seq gần đây; stale seq sau khi bị đẩy khỏi ring có thể tính thêm vào thống kê packet, nhưng vẫn không tăng ledger/DS nếu generation cũ.

- Test Warp CPU và CUDA (`tests/test_v269_phy_ds_blackout_pretrain.py`) bao gồm: cùng origin seq100 từ direct/relay, retry same seq; stale generation (seq khác); independent origin khác; `sum` đúng và khác “global max”.
- V264: HELLO-DV route current next-hop quảng bá quá `max_hops` phải revoke; E2E ACK không đúng destination không giải phóng pending; test không yêu cầu PyTorch, chạy Warp CPU+CUDA thật.
- Hạn chế chưa giải quyết: independence giữa các lần quan sát từ cùng camera qua nhiều giây (temporal correlation) vẫn giả định. `sensor_revisit_cooldown_steps=0` có thể tích lũy nhiều lần từ một góc nhìn. Không đổi Pd/Pf hoặc DS threshold nếu chưa có ablation.
- `enable_peer_dissemination=false` và data mule OFF: GCS routing tự động qua HELLO-DV vẫn có nhưng **không có explicit relay action**. Kết quả V268: oracle khảo sát ở xa GCS confirm26/40, quay lại gần GCS confirm39.875/40; đây là communication bottleneck, không đồng nghĩa lỗi DS.

### Phân biệt môi trường thực nghiệm của nghiên cứu và nguồn gốc công thức

Bài *Sensors* 2026 [4] có sử dụng phép xấp xỉ single knife-edge và **lấy obstacle gây suy hao lớn nhất** để tránh chi phí tính đầy đủ nhiều vật cản, là minh chứng cho **sự tồn tại của lựa chọn mô hình**, không phải phép đo thực địa xác nhận 50m UAV bay dưới mái110m. Mô hình V269 thêm lựa chọn cực đại trên hai mép chiếu mái, cũng chưa được chứng minh tương đương một nghiệm multiple-edge ITU. Nếu công bố paper, mô tả rõ là **dominant-roof single-edge diffraction approximation**.

## 5. Gate trước huấn luyện — kết quả đã chạy / còn thiếu

Thêm `scripts/audits/v269_pretrain_gate.py`. Mặc định **chỉ đọc/kiểm tra cấu hình**, gọi `train_20k.sh` với `V267_DRY_RUN=1`, **không training**:

```bash
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v269_pretrain_gate.py
# Trên Vast 1 GPU (test env):
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v269_pretrain_gate.py --gpu-smoke --envs 1024 --steps 12
# Trên Kaggle T4×2 trước full 20K (chưa chạy):
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v269_pretrain_gate.py --gpu-smoke --require-two-t4 --envs 1024 --steps 12
```

- **ĐÃ KIỂM CHỨNG:** config 50m/FoV50, 20×110m buildings, 40 targets, 7 blackouts, Pd/Pf, DS static sum, masks, pipeline world raw549→actor553 trên CPU torch, GPU runtime E1024×12 trên Vast; 15 Warp CUDA tests PASS và 1 Torch-only test SKIP vì Vast venv không có torch; CPU 12 PASS, 4 CUDA SKIP.
- **ĐÃ KIỂM CHỨNG:** launcher dry-run MATD3+Actor-BN, 2D action, 20k episodes, E1024, steps24000, horizon1200, replay524288 FP32, U4, warmup131072, batch2048; `24000×1024≥20000×1200` đủ số vector-step về mặt ngân sách nếu episode tối đa1200.
- **CHƯA KIỂM CHỨNG:** Kaggle thực tế 2×T4 và CPU↔CUDA cross-device long-run parity; learner full 20k, capacity524288 trên hai T4; trained policy target performance, PHY/Pd calibration ngoài thực địa, 2026 CORE A* ranking cho các hội nghị chuyên ngành. Tuyệt đối không ghi tất cả đã PASS.

**Hướng xử lý trước full training:** khi có Kaggle T4×2, chạy pretrain gate `--require-two-t4` và một learner integration smoke **riêng**, soát replay allocation và end-to-end performance; chỉ sau khi PASS mới khởi động full20K. Dù test thành công cũng không thể chứng minh tất cả bug đều không tồn tại.
