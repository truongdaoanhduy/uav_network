# V364 — MAX đúng Zhang Eq.(16) trên flow và chống spam thưởng GCS + peer

**Ngày:** 2026-12-09 (Asia/Ho_Chi_Minh). **Branch:** `experiment/v364-zhang-max-anti-spam-20261209`. **Từ commit:** V363 `1807726d362b897e0fa7929ef8e7729fd738ad3c`.

## 1. Quyết định khoa học: thực hiện Zhang Eq.(16) MAX trên nguồn thực, không chỉ GCS

Nguồn: Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 2024, DOI `10.1109/TIV.2024.3352581`, Eq.(14–17), Eq.(27–28). Zhang **lấy MAX riêng của số đếm cảm biến dương và âm giữa các UAV**, rồi mới tính Dempster–Shafer mass — **không** lấy MAX trên xác suất, số gói hoặc packet sequence.

V364: với mỗi cell và **receiver** (UAV hoặc GCS), dùng **chỉ những origin đã được receiver quan sát/nhận thành công**:

```text
N+(receiver,cell) = max_{origin thực sự được biết} ledger_pos(receiver,origin,cell)
N-(receiver,cell) = max_{origin thực sự được biết} ledger_neg(receiver,origin,cell)
(mF,mE,mU) = DS(N+,N-, mf=0.8, me=0.8)
```

Đường production V345 **mặc định** `zhang_max_fusion_v364=True`, nhưng giữ cờ `False` để tái hiện SUM trong baseline/ablation. `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v336_alt100_autofov.yaml` vẫn giữ `ds_fusion_mode: sum` **frozen để lưu lịch sử**: **cấu hình có hiệu lực của flow V345 là MAX do factory override**, không được đọc YAML đơn lẻ rồi bảo runtime SUM. `make_world_params` và các legacy V288 tests mặc định vẫn SUM nếu không bật cờ. V364 chỉ hỗ trợ MAX **raw counts không decay**: `static_raw_count=True`, `ds_aoi_eta=0`, fail-closed nếu không đáp ứng.

Đường thực sự đổi sang MAX nhất quán:

1. **Private Actor 95D native F/U** tại cell đang bay: `zhang_local_ds_v280.py` → `_fuse_uq88_v364`.
2. **Pooled DS map** (nếu opt-in ở world khác): `mission_v79_reset_obs.py`; production 95D không lấy 500D map cũ.
3. **DS tại GCS**, reward xác nhận đúng/nhầm/AoI: `_reward_v79` và `_fuse_uq88_v364`.
4. **Global team Zhang Eq.(27)/(28)**: `_compute_zhang_reward_v288` lấy MAX riêng hai count của self-origin observations trên 6 UAV, không đổi `omega1=30`, `omega2=10`, `threshold=.95`.
5. **Biên độ SUM cũ** vẫn khả dụng qua `make_radio_energy_world_v345(..., zhang_max_fusion_v364=False)` và `scripts/audit/compare_zhang_max_sum_v363.py`, giữ trace V363 độc lập với MAX production.

**Không thay:** sensing Pd=.9/Pf=.1, target truth hidden from Actor, frame PHY/MAC/802.11b, HELLO/DSDV, codec DATA, E2E ACK, PA/energy, force action và kiến trúc Hybrid MATD3.

## 2. Hai đường spam (GCS và peer) đã xử lý như thế nào?

**Lỗ hổng thứ nhất:** cùng DS record `origin/cell/gen/count` có thể truyền lại do E2E ACK mất, bằng packet seq mới hoặc relay mới. V362 đã giữ ledger idempotent và tách `stats_gcs` khỏi thông tin mới. V364 **tiếp tục giữ nguyên** PDR và ACK. Không được cấm packet retry vật lý.

**Lỗ hổng thứ hai:** reward cũ `+.2×stats_peer` thưởng cho mỗi packet peer thành công, dù không mang thông tin mới. V364 tạo `peer_novel_evidence_v364` (các entries mới, độc lập packet count) và các counter theo **MAX thật** cho cả GCS lẫn peer.

Quan trọng: **`new accepted entry` chưa đủ để tạo reward** khi chuyển sang MAX. Nếu GCS đã có count positive3 của origin0, nhận thêm origin1 positive1 là một bản ghi mới nhưng MAX vẫn 3: **bonus = 0**, dù entry được lưu. Nếu một snapshot mới nâng MAX từ 3 lên 4 thì mới có thưởng.

Để ngăn một lỗ hổng thưởng tinh vi hơn, **không dùng bonus cố định cho mỗi lần MAX tăng**. Nếu UAV có count cuối cùng 3, gửi 1 packet count3 hay 3 packet count1→2→3 phải nhận cùng tổng thưởng. Vì thế V364 dùng **độ lớn tăng MAX thực tế** cho từng receiver/cell/sign:

```text
Delta_positive = max(0, count_positive_mới - MAX_positive_trước_nhận)
Delta_negative = max(0, count_negative_mới - MAX_negative_trước_nhận)
CREDIT = Delta_positive + Delta_negative

R_hybrid = R_mission_Zhang_MAX + 2.0*GCS_CREDIT + 0.2*PEER_CREDIT
           - 10.0*radio_energy_J - 0.02*MAC_retries
```

Các **counter đơn vị khác nhau** phải tách riêng:

| Counter | Đo gì | Dùng thưởng? |
|---|---|---|
| `stats_gcs` / `pdr_gcs_received` | DATA packet GCS thật sự nhận | Không |
| `stats_peer` | DATA packet peer thật sự nhận | Không |
| `gcs_novel_evidence_v362` | DS origin/cell entry mới được GCS chấp nhận với count tăng so với riêng origin | Không trực tiếp |
| `peer_novel_evidence_v364` | DS origin/cell entry mới được peer chấp nhận với count tăng | Không trực tiếp |
| `gcs_max_gain_v364` | Tổng mức tăng nguyên của MAX-positive/MAX-negative tại GCS | **Có, ×2.0** |
| `peer_max_gain_v364` | Tổng mức tăng nguyên của MAX-positive/MAX-negative tại peer | **Có, ×0.2** |

Trên từng receiver có ledger provenance `(receiver,origin,cell,generation)` nên copy qua các next-hop vẫn giữ `origin` gốc; nhận packet nhiều lần không tạo các nguồn khác nhau. ACK các packet lặp vẫn được phát để xử lý retransmission; energy và retry penalty không được miễn.

Các nguồn số đếm MAX là **cumulative sensor count thực**, không thể bị Actor sửa trực tiếp thông qua lựa chọn `recipient/P_HELLO/P_DATA`. Nếu một tác nhân ngoài được quyền tạo payload giả, giao thức hiện không cung cấp xác thực chống giả mạo; đó là bài toán bảo mật ngoài phạm vi.

### Test thực trên Warp CPU (TDD RED → GREEN)

Các ca đã kiểm qua receiver `_deliver_data_v67`, không chỉ phép toán mock:

- GCS cùng DS record gửi 3 lần, seq khác nhau, hoặc qua relay khác: packet metrics tăng, ledger/count MAX không nhân đôi; thông tin cũ reward0.
- Peer cùng packet seq nhận lại và ACK lại: không có thêm thông tin; peer record với seq mới cũng không được thưởng lặp.
- GCS/peer có MAX3, nhận origin khác MAX1: accept provenance nhưng không tăng reward.
- GCS/peer MAX3 nhận record MAX4: tăng count-credit đúng 1.
- GCS count3 nhận một packet vs count1→2→3 qua ba packet: cùng **3 count-credit**; chẻ packet không làm tăng tổng bonus.
- Dương và âm MAX lấy riêng theo origin; phiên bản cũ có gen thấp hơn không được thưởng.
- Reset có chọn lọc world0 không xóa counter world1.
- Actor 95D dùng MAX cục bộ; reward Eq.(27)/(28) dùng MAX hợp tác; baseline SUM tương thích.
- Revisit cảm biến thật cùng ô ở bước mới vẫn làm tăng số đếm **theo Zhang**; không xem đó là replay packet.

**Caveat rất quan trọng:** MAX + chống duplicate **không ngăn UAV quan sát lại cùng ô nhiều lần** nếu sensing policy nhận các phép đo mới. Trong V364 `sensor_revisit_cooldown_steps=0`, cho phép count mới mỗi bước. Những phép đo ấy có thể tăng MAX và reward nếu sau đó đến GCS/peer. Cơ chế đã xử lý **packet spam** và thưởng theo bản ghi không có ảnh hưởng tới MAX, **chưa** chứng minh không thể 'farm' reward bằng **genuine repeated sensor observations**. Muốn giải quyết bài toán sâu hơn cần thêm ngưỡng correlation/revisit và ablation, không âm thầm áp đặt trái paper Zhang.

**Một caveat reward:** `+2.0/count-increment` và `+0.2/count-increment` **không phải** công thức reward của Zhang hay delta m(U) tại GCS. Chúng là shaping riêng trên **số đếm MAX**; có thể vẫn thưởng ngay cả khi m(F) giảm do bằng chứng âm xung đột. Đã thay đổi MDP và đơn vị reward so với V362: **không so sánh trực tiếp tổng return hoặc checkpoint trước/sau như cùng bài toán**; cần tune hệ số cùng các ablation trước full training.

## 3. Kết quả full-flow CPU thực tế

Mã production runner `scripts/gpu/train_joint_radio_v345.py` được dùng thật, gồm RESET, Actor observation95, action XY/P_HELLO/P_DATA/recipient, MAC/DSDV, receive DS, reward, replay, optimizer và reset.

| Bộ thử | Seed | env × steps | Batch | Updates | GCS packets | GCS accepted entries | GCS MAX count gain | Peer packets | Peer accepted entries | Peer MAX count gain |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 43 | **1024 × 2** | **2048** | **4** | 263 | 2.220 | 2.143 | 4.903 | 41.823 | 19.435 |
| Pilot | 44 | **1024 × 2** | **2048** | **4** | 536 | 4.705 | 4.319 | 4.629 | 39.497 | 19.095 |
| Stress | 44 | **256 × 20** | **1024** | **68** | 3.131 | 61.551 | 59.067 | 12.175 | 208.154 | 202.029 |

Cả ba: **loss hữu hạn, không MAC overflow, CPU Warp thực**. JSON raw lưu kết quả/hardware/status. Công suất radio RX=.25 W, IDLE=.2 W. 1024env pilot chỉ 2 vector steps và 4 training updates — **không phải hội tụ MATD3 hay full 20.000 episodes**. Trong V364 kết quả counter `gcs_novel_evidence` của runner là alias count-gain, còn `gcs_accepted_entries` là số entries mới theo provenance; không được đổi nhãn chúng với packet count.

## 4. Kiểm toán gate và sự tương thích

- TDD ban đầu **7 FAIL**, sau đó GREEN; bổ sung RED về chia 1→2→3 đã bắt được bug thưởng theo số packet tăng count; GREEN sau khi đổi sang delta MAX. Source tests ở `tests/test_v364_zhang_max_production_antispam.py`.
- `tests/test_v356_g07_source_gate.py`: có thêm regression packet spam GCS + peer, truyền lại mất ACK, MAX gain, selective reset.
- `tests/test_v357_g08_source_gate.py`: xác nhận Eq.(16) MAX thật trong Actor/GCS và Eq.(27)/(28), baseline SUM, phép đo cảm biến mới.
- `tests/test_v359_g10_source_gate.py`: Actor 95D MAX/cục bộ không lộ oracle.
- `tests/test_v360_g11_source_gate.py`: training runner MAX, reward không dựa packet.
- `tests/test_v353_full_flow_gate.py`: fresh world có MAX, reward, peer/GCS reset counts, đầy đủ Actor→PHY/MAC→DS→reward→replay.
- **G01–G11 đều được REOPENED trước khi sửa shared production sources**, cập nhật SHA của các nguồn thay đổi và khóa lần lượt, mỗi gate có test riêng **và tiến trình full-flow mới 3/3 PASS**. `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py` đã kiểm **11/11** hợp lệ.
- `tests/test_v361_g12_evidence.py` được cập nhật chỉ để so bằng chứng historical V361 với `git show` nguồn fullflow **đúng commit V361**, không sửa benchmark JSON cũ. `G12` vẫn **PENDING**.
- `scripts/audit/compare_zhang_max_sum_v363.py` dùng `zhang_max_fusion_v364=False` khi tái hiện trace SUM V363. Audit MAX/SUM V363 lịch sử vẫn đúng và so sánh được.

## 5. Giới hạn và bước tiếp theo

1. **Chưa** chứng minh chống mọi dạng gian lận cảm biến, chống nguồn giả, chống tương quan sensor hay không có incentive revisit dưới long training. Đây là chống **replay/split/duplicate DATA reward**, không phải chứng minh chính sách tối ưu.
2. **G12=PENDING**: máy Sandbox không có driver CUDA, chưa đo CPU↔CUDA parity hoặc huấn luyện 20k, replay pilot còn cap4096 khác mục tiêu 500k/1M.
3. Cần ablation MAX vs SUM khi train đầy đủ, chỉnh thưởng MAX-count, đo xác nhận đúng/nhầm, AoI GCS, số packet, RF Joules, PDR, học lặp sensing và hội tụ.

### Tái hiện

```bash
cd /home/aduy/Documents/NCKH/UAV_V337_LEARNED_HELLO_POWER_20261208
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v364_zhang_max_production_antispam.py tests/test_v356_g07_source_gate.py tests/test_v357_g08_source_gate.py tests/test_v353_full_flow_gate.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Không tự bật Vast.ai / Kaggle, không phát sinh chi phí GPU.**
