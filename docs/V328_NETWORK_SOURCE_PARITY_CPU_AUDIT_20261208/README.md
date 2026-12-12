# V328 — Kiểm toán networking V327 đối chiếu UavNetSim gốc (CPU)

**Ngày:** 08/12/2026. **Nhánh audit:** experiment/v328-comprehensive-network-cpu-audit-20261208. **Production baseline:** V327 commit 561748bc162fd361386643c389b1c2d0e8875d51. **Submodule UavNetSim pinned:** c2703f24eb58cdb557a5f67ded5c7b0368a964ed, không sửa.

**Không sửa production trong nhánh audit.** Tất cả ca chạy bằng CPU của Sandbox, không thuê Vast, không CUDA, không checkpoint. 7/7 case tái hiện được **sai khác**; PASS của chúng không có nghĩa là UavNetSim và Warp tương đương. Các test nguồn/hồi quy và tích hợp đều có phạm vi hữu hạn; KHÔNG thể kết luận mọi bug mạng đã hết.

## 1. So sánh chức năng: giống và khác

| Thành phần | UavNetSim original | V327 Warp | Kết luận |
|---|---|---|---|
| 802.11b / RF constants | 2.4GHz, 2Mbps, Tx0.1W, NF7dB, SINR6dB, CCA−82dBm | Đọc trực tiếp từ source pin | Giống constants; numeric30 PASS |
| Timing CSMA/CA | CWmin31, SIFS10µs, slot20µs, DIFS50µs, ACK timeout180µs, retry5 | Port từ source | Giống tham số và nhiều MAC traces, không exhaustive |
| A2A LoS/NLoS | phy/a2a.py; source config mặc định online nhưng có a2a | Chọn source A2A free-space/urban | Công thức tested khớp; khác lựa chọn backend default |
| CCA/SINR | phy/channel.py fractional overlap, channels1/6/11 | Port các công thức/overlap | Numeric/source randomized PASS; không full event ordering |
| PHY cập nhật động | A2A cache refresh 100ms hoặc từ1m, mobility GaussMarkov update100ms | Network gain cố định trong n.step(1s), di chuyển rồi mới refresh | Sai khác lớn về chuyển động; source d100→125m gain ratio0.64 |
| Channel selector | Chọn1/6/11, overlap nếu abs(delta)<5, Python MT19937 | 1/6/11, SplitMix64 | Giống lựa chọn/chồng lấn, khác random tape |
| MAC scheduler | SimPy coroutine + Resource(1), feed_packet poll10µs, listen poll1µs | Kernel Warp event loop | Source-matched tests PASS; same-time arbitrary order unproven |
| DATA/HELLO order | Một transmitting_queue Python mixed FIFO theo thời gian enqueue | DATA queue riêng, HELLO ưu tiên khi pending | **Sai khác #1**: DATA101 trước HELLO201 nhưng phát HELLO201 tại520µs |
| DATA queue | Upstream max_queue_size200 cho DATA | q_cap200 | Cùng giới hạn selected DATA admission |
| HELLO control FIFO | Python queue.Queue không maxsize | DSDV control FIFO200/radio từ V327 | Source unbounded vẫn khác; 201st synthetic fail closed |
| DSDV seq/HELLO | Sequence, periodic HELLO, triggered, purge0.5s | Port original theo source | Source tests PASS trong phạm vi |
| DSDV metric max-hop | DSDV source lưu metric7 nếu nhận advertised metric6 | max_hops6, metric7 invalid | **Sai khác #5** xác nhận CPU |
| DSDV waiting list | Poll0.6s; drop khi now>deadline | Poll0.6s, V327 đã sửa waiting strict | Tương đồng biên waiting; không mọi tie order |
| Feed DATA at expiry | Source Drone.feed_packet chỉ xử lý khi now<deadline | Warp V327 có thể admit đúng now==deadline | **Sai khác #3** xác nhận CPU |
| Receive DATA after expiry | Source network packet_reception không kiểm deadline ở đích | Warp check now>=expiry, ghi stats_ttl rồi hop ACK | **Sai khác #2** xác nhận CPU, có thể chọn làm freshness policy |
| Hop ACK | DSDV AckPacket direct PHY unicast sau SIFS, không xin MAC Resource | Warp direct ACK sidecar8/radio | Cùng cơ chế; đủ cho6 UAV theo source MAC bound; >8 guard |
| MAC retries | Source resend, frozen backoff, per-packet attempts | Port source retry/backoff | 150 common MT19937-controlled source-vs-Warp traces PASS trong case giới hạn |
| Duplicate DATA | Source global delivered packet set unbounded | Ring16 seq/receiver/source | **Sai khác #4**: 17 seq mới rồi replay seq1 Warp coi mới |
| Packet lifespan | Source10s, nguồn feed_packet có expiry; node nhận chỉ kiểm hop-TTL | Warp10s với additional RX expiry rule | Khác điều kiện nhận và phát |
| DATA workload | Source payload default1024B + header58B (4328µs) | DS app: 58B+12B+8B×N, N=1..62 (312..2264µs) | Khác workload có chủ đích; phải matched packet length để so PDR |
| HELLO size | 90B/360µs | 110B/440µs | +20B x,y,vx,vy,timestamp để Actor thấy peer sau RF decode |
| GCS | Source chỉ Drone, không class GCS chuyên biệt | Node GCS cố định (0,0), anten RF1.5m trial | Project extension, A2A→ground chưa physically validated |
| Blackout | Source có building/terrain, không binary radio blackout zone | Endpoint vào blackout ⇒ gain0, có thể overlap building | Project extension, không gọi là source LoS |
| DS/AoI | Source không có Pd/Pf, DS grid, AoI, watermark | Evidence DS grid20×20 và AoI | Project app extension |
| E2E app ACK | Source chỉ có AckPacket từng hop | DS pending/E2E ACK distinct | Project extension, V326 phantom ACK fixed |
| PDR denominator | Source record_generated mọi DATA lúc sinh, dù chưa có route | Action GCS muốn gửi nhưng không có route ⇒ không inject/không offered | **Sai khác #7** về thống kê, không so PDR trực tiếp |
| Traffic metrics | Source network-generated PDR, latency per packet, hop TTL retries | DS GCS-only/conditional offered cohort | Phải ghi rõ hai metrics definitions |
| Mobility/energy | Source GaussMarkov3D/Zeng energy | Zhang RL movement speed50 acceleration10, mission battery | Mission-defined không phải UavNetSim mobility parity |
| Alternatives | Source TDMA, ALOHA, Greedy, DSDV | Chọn CSMA/CA + DSDV | Source có sẵn alternatives, chọn khác mặc định |
| Other bounded structures | Python list/dict/queue grow | DSDV seen1024, source attempt512, ACK8, FIFO200 | Bounded fail-closed, strict unbounded parity not proven |

## 2. Bảy sai khác đã tái hiện trên CPU

| ID | Độ ưu tiên so với source | Counterexample & file |
|---|---|---|
| #1 | P0 MAC/parity | mixed_fifo_priority.py: queue source DATA101→HELLO201; Warp first HELLO201 at520µs; source entities/drone.py queue.get và Warp events_v67.py HELLO-preempt |
| #2 | P1 source semantics | late_receive_expiry.py: original DSDV counts 1 decoded DATA (expired while in flight), Warp counts0 GCS +1 TTL và ACK; Warp events_v67.py uses now>=expiry |
| #3 | P1 rare deadline | exact_expiry_send.py: source feed_packet refuses DATA at now==expiry; Warp _select_routable_slot_v67 returns packet slot0 |
| #4 | P2 under burst | duplicate_ring16.py: source set recognizes old seq1 after17 unique seq; Warp ring16 forgets and counts new |
| #5 | P2 routing policy | dsdv_max_metric.py: source DSDV route metric7 seq10 accepted, Warp max_hops6 route=-1 dist127 |
| #6 | P0 model validity | a2a_snapshot.py: original source 100ms/1m snapshot; mission freezes 1s, 100m→125m path gain becomes0.64× source |
| #7 | P0 metrics | pdr_offer_action_gate.py: source record_generated=1 even without route; Warp action=GCS, dirty evidence1, no route ⇒ resolved dst−1, PDR offered0 |

**Cảnh báo:** #1 xảy ra khi mix traffic pending, #6 có thể tác động trực tiếp khi UAV di chuyển, #7 định nghĩa cohort khác trên mặc định. #2/#3 là TTL time-boundary semantics, có thể nghiên cứu kiểu khác nhưng không source-equal. #4 xảy ra khi nhiều >16 seq khác nhau được nhận trước duplicate cũ — với rate1/step và TTL10s, occurrence mặc định chưa được chứng minh. #5 route7 có thể vượt TTL mạng nên tác động đến PDR chưa đo.

## 3. Bằng chứng CPU

- Original pinned UavNetSim test suite: **28 PASS**.
- Original source numeric conformance: **30** config/formula numbers matched; 12 groups inventory PASS.
- Production test suite V300–V327: xem evidence; **291 PASS, 64 SKIP, 2 DESELECT** trên CPU; CUDA not run.
- 7 counterexample script trong scripts/gpu/audit_v328_cases/ chạy từ original UavNetSim + Warp V327: **7/7 confirmed different**. Không được xem là 7 test “parity PASS”.
- MATD3+network CPU 256env×60 vector steps: **integration PASS**, 15,360 replay, 60 learner updates, control lost0, 60 overflow-checked; 20,614 *offered* DATA, 20,553 received (~99.704% PDR chỉ trên offered cohort).
- MATD3+network CPU 1024env×5 vector steps: **integration PASS**, 5,120 replay, 5 updates, control lost0, 5 overflow-checked; 24,500 offered→24,500 GCS received. Số này **không đo tất cả requests khi route thiếu**.
- V327 64env×250 CPU: 16,000 replay,249 updates, control lost0, all overflow checks PASS.
- V327 common random backoff source MT19937→Warp preimage 150/150 controlled DATA/ACK MAC trace PASS, nhưng channel/jitter/full-DV không cùng MT tape.
- No GPU/Vast was used, no V328 CUDA verdict, no 20k episode convergence claim, no exhaustive all-states equivalence.

## 4. Hướng xử lý đúng trước khi viết paper

**Nếu strict UavNetSim packet equivalence:** dùng một arrival-order thống nhất giữa HELLO và DATA (không tự ưu tiên HELLO); phân biệt waiting-list strict > và feed_packet strict <; chọn source parity hay explicit application freshness cho RX; kiểm tra route metric7 và dedup capacity; source-vs-Warp differential dùng chung backoff, channel và jitter, không chỉ seed số giống nhau.

**Nếu dùng UavNetSim làm simulation baseline rồi thêm chức năng:** các extensions GCS, blackout, DS, E2E ACK và +20B HELLO hoàn toàn có thể giữ nhưng phải ghi rõ workload đổi, A2A update1s thay vì 100ms, policy priority khác, và công bố cả attempted-action/send-generated/admitted/offered/delivered riêng. Nên benchmark PDR/AoI theo khoảng cập nhật RF100ms và theo 1s trước khi train20k.

**Giới hạn còn lại:** Python unbounded vs GPU bounded; các tie scheduling chưa chứng minh exhaustive; Sionna RT và A2G riêng chưa được bật/thẩm định; CUDA không chạy tại Sandbox CPU; không thể kết luận không có bất kỳ lỗi nào khác.

**V328 chỉ thêm script audit, report và evidence, KHÔNG sửa mã production V327 hoặc source UavNetSim.** Các sai khác đang được trình bày như lỗi parity hoặc lựa chọn mô hình, không được tuyên bố đã FIX.
