# V316 – Đối chiếu UavNetSim SimPy gốc với Warp GPU (07/12/2026)

**Source gốc không chỉnh sửa**: [UavNetSim](https://github.com/Zihao-Felix-Zhou/UavNetSim), commit `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`.

## Quyết định duy nhất

Giữ duy nhất `scripts/gpu/train_fullflow.py` làm lối chạy huấn luyện chính: UavNetSim-derived analytic A2A + DSDV + CSMA/CA 802.11b một kênh → truyền dữ liệu DS/AoI về GCS → MATD3 FP32, 1024 môi trường. Không tạo thêm model/PHY/routing production phụ.

**Sửa hành vi nguồn chính xác**, kể cả đặc tính không half-duplex của UavNetSim: network-layer ACK đi qua PHY mà không chiếm khóa MAC `channel_states`, do đó một UAV *có thể phát ACK và DATA cùng lúc*. Điều này có thể **không hợp lý về thiết bị radio vật lý**, nhưng là hành vi của source được chọn làm chuẩn. Với mục tiêu làm baseline theo original UavNetSim, V316 giữ nó thay vì ép radio half-duplex.

## Những nguyên nhân gốc và sửa đúng theo code

1. **ACK do network layer sinh độc lập MAC**: `routing/dsdv/dsdv.py`, `routing/greedy/greedy.py`, `phy/channel.py`. V315 đã ép half-duplex khiến UAV1 DATA phát 560µs thay vì 430µs. V316 thêm ACK PHY sidecar riêng và tính SINR giao thoa theo thời gian, số liệu nguồn ACK 502µs SINR khoảng 2,21527 dB, ngưỡng 6 dB. ACK bị mất, dẫn đến retry tương ứng.
2. **Test oracle từng gán gain UAV0↔UAV2=0 chỉ cho Warp**, trong khi SimPy không. V316 dùng cùng mọi cặp gain A2A: tránh lệch busy/CCA do điều kiện đầu khác nhau.
3. **`Drone.feed_packet()` poll 10µs** trước khi MAC nhận packet; `CsmaCa.wait_ack()` retry trực tiếp, không đi qua cùng poll. V316 lưu pha coroutine `feed_packet` và chỉ cập nhật pha sau DATA đầu tiên, **không** sau retry.
4. **`CsmaCa.listen()` poll 1µs**, SimPy event tie-order trên MAC grant và việc quan sát busy. V316 trì hoãn listener của DATA đúng 1µs tại thời điểm bắt đầu tranh chấp, nhưng xử lý direct PHY ACK ngay.
5. **`CsmaCa.wait_idle_channel()` poll theo slot 20µs** (từng process riêng); V316 thêm `source_busy_slot_due` để giữ pha 20µs kể từ lần listener thực sự bị ngắt. Bộ trace comparator cũng theo dõi timer này để không bỏ qua frame đã phát.
6. **Nguồn relay DATA retransmit kể cả bản sao đã nhận**; Warp V315 trước đó dedup gói ứng dụng trên relay, làm thiếu DATA ở hop sau. V316 tái hiện nguồn trong mode DSDV.
7. **DataPacket cùng ID giữ số lần `number_retransmission_attempt[radio]` qua các bản sao**. V316 thêm bảng attempts theo nguồn/sequence và đếm đúng CW khi gặp lại gói. GPU bảng hữu hạn 32 bucket/mỗi nguồn và route, lỗi collision đang hoạt động phải fail-closed.
8. **PHY airtime của direct PHY ACK** phải được ghi vào thống kê chứ không chỉ airtime của MAC; V316 đã sửa.
9. **DSDV**: vẫn giữ bản sửa V315 independent purge 0,5s, triggered immediate HELLO, forwarding cùng packet ID, ID dedup, poisoned metric refresh expiry, no-op `Dsdv.penalize()`, FIFO32 fail-closed.

## Bằng chứng kiểm thử

Lệnh chứng thực toàn bộ trace 1–6 hop × payload 20 và 508 byte:

    export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
    python scripts/gpu/generate_v311_uavnetsim_source.py --check
    python scripts/gpu/audit_v314_uavnetsim_conformance.py --output /tmp/uavnetsim_source_29.json
    python scripts/gpu/audit_v316_source_phy_mac.py --device cpu --output /tmp/v316_source_vs_warp_12_traces.json
    python -m pytest -q tests/test_v316_source_multi_hop_packet_traces.py tests/test_v316_original_multiflow_source_parity.py tests/test_v316_source_two_hop_exact.py

**12/12 kiểm thử 1–6 hop × payload 20B, 508B PASS** trên CPU ở cấu hình tĩnh, mỗi test một DATA end-to-end, dùng các giá trị backoff khớp nguồn. Tất cả DATA TX start/end, ACK TX start/end và unique DATA delivered khớp; trong trường hợp hai-hop gói bị mất ACK, retransmission cũng khớp. Test hai source phát cùng lúc với đường ẩn NLoS giữa họ cũng PASS trên CPU trong kịch bản kiểm soát. Các bài source DSDV triggered/purge/duplicate retry cũng có unit tests trong `tests/test_v315_dsdv_event_parity.py`.

Nguồn MAC/Channel/Drone chạy class gốc không sửa và dùng **wrapper Greedy/static next-hop** cô lập PHY/MAC, chứ không chạy toàn bộ source DSDV+mission đồng thời ở các kịch bản một packet. Source DSDV chính xác được kiểm ở bộ tests DSDV khác.

**Config**: audit 29/29 field nguồn UavNetSim pinned, gồm DSDV purge 500000µs, feed poll 10µs, DIFS50µs, SIFS10µs, SLOT20µs, ACK airtime120µs, PHY/CCA/CW/source constants và các trường khác. Cả số và công thức trích từ original source, không tự phát minh hằng số.

**CPU regression V298–V316 sau tất cả các sửa**: **250 PASS**, 29 CUDA-only skipped, 1 frozen-history case excluded. Xem evidence/cpu_250pass_final.log.

**Kiểm soát ngẫu nhiên đa seed:** 36 cặp cấu hình payload20/508 × hop1–6 × seed44/45/77 đều khớp; 10 seed của bài hai UAV tranh chấp (44,45,46,47,77,99,101,103,555,1234) cũng khớp. Bằng chứng ở evidence/multiseed_36_and_hidden10_source_cpu.json. Đặc biệt seed1234 trước đó lệch 8µs vì Warp áp dụng feed_packet poll 10µs lần nữa khi backoff đã bị ngắt (frozen). Điều kiện polling mới được sửa theo tiến trình CsmaCa.mac_send gốc, không phải bù timestamp tùy tiện.

## Các giới hạn **chưa chứng minh** — tuyệt đối không ghi toàn bộ source bằng nhau

- **Original SimPy full event ordering trong mọi traffic**, channel tie-order, nhiều luồng di động/đụng độ/backoff ngẫu nhiên và full trace trên 1000 step chưa được chứng minh.
- **RNG nguồn Python Mersenne Twister khác GPU SplitMix64**. Bộ differential test hiện sử dụng controlled preimage để đồng bộ 2–3 lần rút ngẫu nhiên; không có quyền suy ra mọi lần rút ngẫu nhiên tương đương.
- **DSDV `check_waiting_list` 0,6s, tất cả triggered routing behavior và unbounded Python queues/processed-ID lists** chưa được thay thế đủ trong GPU. DSDV FIFO32 và dedup ring64 có giới hạn và báo lỗi thay vì im lặng.
- **Nguồn ACK direct PHY có thể sinh nhiều ACK chồng nhau trên cùng nút**, hiện GPU sidecar chỉ có một ACK hoạt động cho mỗi nút. Trường hợp vượt giới hạn báo lỗi thay vì âm thầm đồng nhất.
- **Original channel model có A2A cache/revalidation ~100ms hoặc khi di chuyển ≥1m**, còn kịch bản GPU hiện tính gain ở tick mission; giữa tick khi UAV di chuyển, tất cả trace chưa được so với original.
- **Gói DATA ứng dụng DS/GCS, 20B pose HELLO, blackouts, buildings, AoI và E2E watermark** là phần mở rộng của nghiên cứu, không thể yêu cầu bit-by-bit giống nguyên gốc UavNetSim.
- **20k episode MATD3 và heldout evaluation 1000-world** chưa chạy; smoke integration không chứng minh học hội tụ hay PDR toàn episode.

**Kết luận kỹ thuật:** exact trace đã chứng minh cho **những 12 trường hợp đối chứng** và controlled two-source topology; không thể chứng nhận bất kỳ mã Warp song song nào 100% giống SimPy *trong mọi input* chỉ từ các test hữu hạn. Giữ original upstream không chỉnh sửa. Không commit/push GitHub khi chưa có chỉ đạo.

## Những lựa chọn bỏ khỏi production

Không kích hoạt Greedy, historical HELLO/path-vector, Sionna RT, multichannel, app peer dissemination, data mule, MASAC, BN/LN baselines, safety shield hay learned communication. Những file lịch sử và UavNetSim gốc vẫn giữ trong `third_party`, `tests` để đối chứng khoa học; không biến thành nhiều entrypoint production.

Bản V316 thay thế kết luận half-duplex V315; **không dùng lại kết luận V315 rằng two-hop không thể khớp** vì nguyên nhân đã được khắc phục.
