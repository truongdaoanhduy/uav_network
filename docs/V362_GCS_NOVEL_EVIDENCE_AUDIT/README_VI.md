# V362 — Chống lách reward bằng cách gửi lặp DATA về GCS

**Nhánh:** `experiment/v362-gcs-novel-evidence-anti-spam-20261209` dựa trên V361 commit `107d965fbdcde836d2a01365b3fffb8a93d85659`.

**Vấn đề:** Actor có thể chọn GCS và tạo packet seq mới mang lại **cùng** evidence sau khi mất E2E ACK. GCS DS ledger đã idempotent theo `(origin,cell,generation)` nhưng runner vẫn dùng `+2 × pdr_gcs_received` để thưởng DATA thành công. Packet throughput được thưởng không phản ánh thông tin DS mới. Thử thật packet RX: cùng một bằng chứng trong 3 packet seq khác nhau → `stats_gcs=3`, GCS ledger vẫn có 2 positive observations, receive timestamp/AoI không đổi; trước sửa hybrid shaping `+6` dù chỉ tiếp nhận evidence lần đầu.

## 1. Đối chiếu paper Zhang: giống khác và tiêu chí sửa

Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Trans. Intelligent Vehicles, 2024, DOI `10.1109/TIV.2024.3352581`, **trang 3831**, Eq.(14)/(15) tăng số lần sensor quan sát thật; Eq.(16) lấy MAX theo các UAV khi tổng hợp số positive/negative; **trang 3833**, Eq.(27) thưởng giảm ignorance, Eq.(28) thưởng target belief vượt threshold. Paper **giả định radio liên lạc đầy đủ thời gian thực**, không mô hình packet retry mất E2E ACK, DSDV hay reward DATA giao thành công. Vì vậy không được nói paper Zhang đã giải bài toán mất ACK nhiều hop; chỉ có tính chất không đếm mỗi lần chia sẻ bản ghi giống nhau.

V362 **KHÔNG** thay MAX/SUM của DS hay Eq27/28 đã có từ V357, không thay observation/action/routing. Bài toán này chỉ sửa **reward phụ theo mạng**. Multi-origin cumulative ledger hiện là `(receiver,origin,cell)`, so generations + positive/negative counts. Mỗi quan sát thật có thể thay đổi count nhưng gửi lại cùng record/seq mới không làm thay đổi count.

## 2. Hợp đồng thiết kế đã triển khai

### Tầng mạng: packet delivery ≠ information delivery

`research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py::_deliver_data_v67` có 2 số đo khác nhau:

- `stats_gcs` và `pdr_gcs_received`: **packet statistics**, giữ nguyên cho PDR, delay và goodput. Packet seq mới với cùng DS vẫn được xem là packet DATA mới theo metric mạng; retry cùng seq không được double PDR. Không hề sửa chúng.
- **Mới:** `gcs_novel_evidence_v362`, một số nguyên theo environment, tăng **một đơn vị cho mỗi DS entry** đã được receiver GCS **chấp nhận** và có ít nhất một cumulative count `pos/neg` cao hơn bản ghi hiện có của chính `(origin,cell)`. Trên Aoi-EWMA profile production: `generation > previous_generation` phải đúng để chấp nhận; gen mới mà count y hệt **không có reward**. Hai entry độc lập trong cùng DATA có thể tạo 2 credits; gửi lại một entry qua 10 packet seq chỉ tạo một credit.

Không cộng n lần khi nhận n packet. Không tin `origin` từ người chuyển tiếp là một origin mới; packet luôn giữ origin gốc trong codec. Việc nhận DATA và sinh ACK vẫn xảy ra kể cả khi packet không có thông tin mới.

`state_v67.py`, `layout_v67.py` tạo trường int32 mới 4B/world, và `reset_v67.py` reset có chọn lọc theo environment. Bộ đếm này không được trao cho Actor như một quan sát oracle.

### Tầng reward Hybrid MATD3

Trước V362:

```
R = R_mission_Zhang + 2 * received_GCS_PACKETS
                    + 0.2 * received_peer_PACKETS
                    - 10 * radio_energy_J - 0.02 * MAC_retries
```

Sau V362:

```
R = R_mission_Zhang + 2 * received_NEW_GCS_DS_ENTRIES
                    + 0.2 * received_peer_PACKETS
                    - 10 * radio_energy_J - 0.02 * MAC_retries
```

**Đây là một reward MDP MỚI**, không cùng đơn vị và phân bố với `+2×packet` cũ. Chuyển từ 2 điểm/packet sang 2 điểm/entry **có thể tăng reward rất nhiều khi một packet chứa nhiều entry mới**. Hệ số `2.0` là tham số dự án, cần ablate/tune lại khi chạy training dài hạn; không tuyên bố là Eq.(27)/(28) Zhang hoặc đã chứng minh hội tụ. Mỗi entry có thể đại diện nhiều lượt sensor count tích lũy, không phải một phép đo riêng. Reward theo số entry mới không phải đúng bằng Shannon information gain hay delta DS ignorance. Nếu muốn reward theo DS belief improvement tại GCS cần thiết kế và kiểm chứng bước tiếp theo, **chưa làm trong V362**.

Cơ chế hiện nay **loại bỏ động cơ thưởng cho gửi lại dữ liệu cũ** về GCS, **không cấm việc truyền lại packet về mặt vật lý**. Nếu E2E ACK bị mất, gửi lại vẫn cần thiết để bảo đảm độ tin cậy; những lần đó tiếp tục tốn airtime/pin và có thể sinh ACK, nhưng không kiếm thêm `+2` nếu không có DS mới. Policy cũng không được phép tạo giả `origin/generation/positive_count` bằng action; chỉ chọn recipient/power. Chưa kiểm tra đối thủ kiểm soát trực tiếp payload.

## 3. RED → GREEN và kiểm toán G07

Trước sửa, `tests/test_v362_gcs_novelty_antispam.py` **7 FAIL** (thiếu GCS novel evidence metric và reward helper). Sau khi sửa và mở rộng, **10 PASS**:

1. Cùng `origin/cell/gen/count`, 3 packet có seq11/12/13 → `stats_gcs=3`, `gcs_novel_evidence_v362=1`, DS không tăng, AoI không đổi.
2. Cùng count nhưng generation tăng → GCS có thể nhận snapshot mới theo cơ chế cũ, **reward information credit vẫn 0**; khi count thực sự tăng mới nhận credit.
3. Packet trộn duplicate + origin1 cell cũ + origin0 cell mới → chỉ các entry mới được credit.
4. Stale generation không vượt qua điều kiện receiver và không có credit.
5. Cùng exact packet seq đến hai lần → packet stats không cộng trùng, ACK vẫn phát, không double credit.
6. Selective reset 2 worlds: counter reset chỉ world chọn, world khác nguyên trạng.
7. Hai test reward helper: no-activity/duplicate packet không thể tự thêm positive bonus khi novel=0.
8. **Real Hybrid MATD3 world pilot** 4env×10step: training finite, GCS packet và novel evidence có hai số riêng, reward information =2×novel.
9. Cùng bản ghi `origin=UAV0` nhưng lần nhận sau chuyển tiếp từ **radio UAV1** với packet seq khác: vẫn credit một lần.

Bổ sung 5 bài anti-spam vào `tests/test_v356_g07_source_gate.py` khiến **G07 18/18 PASS**. Đây là các test dùng `_deliver_data_v67` **receiver Warp thực**, nhưng một số packet được chuẩn bị trực tiếp trong queue tại test để kiểm soát exact seq/generation. Test hiện có `tests/test_v305_gpu_ack_e2e.py` kiểm riêng real source injection + E2E ACK, và `tests/test_v353_full_flow_gate.py` kiểm end-to-end radio/Actor/reward/replay. **Không khẳng định ba packet RED đã được chạy xuyên PHY/MAC event scheduler trong chính cùng một bài test.**

## 4. Kiểm thử thực tế CPU 1.024 env, seed 44

Bằng chứng `real_cpu_1024_b2048_u4_seed44.json` được chạy từ real runner V362, profile `V362_JOINT_HYBRID_MATD3_GCS_NOVEL_DS_REWARD_CPU_PILOT` và SHA production source đã lưu trong JSON:

| Thuộc tính | Giá trị |
|---|---:|
| Environments | **1.024** |
| Vector steps | 2 |
| Batch size | **2.048** |
| Updates/vector step | **4**, hoàn tất 4 optimizer updates |
| Packet DATA mới giao tới GCS | **536** |
| Bản ghi DS mới được GCS tiếp nhận | **4.705** |
| Bonus GCS theo DS mới | **9.410** |
| Loss / MAC overflow | finite / 0 |
| Tổng thời gian pilot | **8,731 giây** trên CPU, không phải GPU |

Con số **536 packets và 4.705 DS entries khác nhau vì mỗi packet có thể chứa nhiều entry**. Với V361, +2×536 = 1.072 reward từ packet; V362 tính +2×4.705 = 9.410. **KHÔNG so sánh hai return này như cùng MDP, cũng không diễn giải phần thưởng lớn hơn là policy học tốt hơn.** Số 865,11 MiB trong JSON là process RSS **đo sau khi pilot hoàn tất**, **không phải peak RSS**. CUDA driver vẫn không có, CPU↔GPU parity chưa chạy; 20k episodes chưa hoàn tất.

## 5. Bằng chứng gate và self-review

Vì `state_v67`, `layout_v67`, `mac_v67`, `reset_v67`, `train_joint_radio_v345` là shared source của full-flow, toàn bộ **G01–G11 được REOPENED trước khi sửa**. Thêm SHA nguồn shared thật vào 11 gate và cập nhật riêng SHA `test_v356_g07_source_gate.py`/`test_v362_gcs_novelty_antispam.py` của G07. Mỗi gate được reclose **tuần tự**, chạy local pytest fresh process rồi một full-flow mới từ reset riêng:

| Gate | Local tests | Mỗi gate full-flow riêng | Kết quả |
|---|---:|---:|---|
| G01 ingress | 13 PASS | 3 PASS | LOCKED_CPU |
| G02 HELLO | 8 PASS | 3 PASS | LOCKED_CPU |
| G03 recipient | 9 PASS | 3 PASS | LOCKED_CPU |
| G04 PHY/CCA | 10 PASS | 3 PASS | LOCKED_CPU |
| G05 MAC/ACK | 4 PASS | 3 PASS | LOCKED_CPU |
| G06 DSDV | 17 PASS | 3 PASS | LOCKED_CPU |
| G07 DS/E2E/AoI + anti-spam | **18 PASS** | 3 PASS | LOCKED_CPU |
| G08 Zhang Eq27/28 | 16 PASS | 3 PASS | LOCKED_CPU |
| G09 Zeng/pin | 16 PASS | 3 PASS | LOCKED_CPU |
| G10 Actor 95D | 18 PASS | 3 PASS | LOCKED_CPU |
| G11 Hybrid MATD3/replay | 13 PASS | 3 PASS | LOCKED_CPU |

Sau đó `scripts/audit/verify_gate_locks_v349.py` **11/11 matching SHA** và `scripts/audit/verify_fullflow_attestations_v353.py` **11/11 VALID**. `G12=PENDING` vì chưa có CUDA parity, replay500k/1m và long training.

Các test bổ sung `tests/test_v361_g12_evidence.py` được sửa để xác minh nguồn benchmark V361 **trong commit V361 gốc** (`git show 107d965...:<source>`), không đòi code hiện tại giống hệt V361. Bằng chứng JSON V361 không bị sửa, giữ tính lịch sử; V362 có JSON pilot riêng. `tests/test_v361_g12_capacity.py` test GPU-only fail-closed trên manifest in-memory chuẩn hóa gate prerequisites, không bypass thực tế.

Tổng hợp selected regressions sau sửa: **50 PASS / 1 SKIP CUDA**, gồm GCS tests, source G07, fullflow, historical V361 evidence, closure controls. Tự rà soát `100x-solo-audit` profile train: **4/4 PASS**, dùng chính AI đang viết code (**SELF-REVIEW**, không phải một reviewer độc lập). Không thực hiện GPU benchmark hoặc full 20k.

## 6. Giới hạn chưa giải quyết (ngoài yêu cầu lần này)

1. **Peer delivery shaping `+0.2×stats_peer` vẫn là thưởng theo packet**. Nó có thể có incentive tương tự qua peer, **chưa sửa** vì người dùng yêu cầu xử lý GCS trước.
2. Reward Eq27/28 Zhang tính từ cooperative DS của simulator, không phải chỉ GCS DS. V362 không thay phương pháp đó.
3. Phương pháp fusion MAX của Zhang hay SUM theo provenance đang là đề tài riêng, **không thay đổi** trong bản sửa này.
4. Actor vẫn có thể tạo dữ liệu cảm biến mới bằng việc quan sát lại các ô. Đây là **phép đo thật mới**, không phải lặp packet cũ; xử lý correlation/confidence cần kiểm chứng riêng.
5. Không thể ngăn tuyệt đối mọi DATA phát lại khi ACK bị mất mà vẫn giữ reliability. Sửa V362 loại bỏ phần **thưởng GCS sai**, không cấm truyền lại về mặt vật lý hoặc bảo đảm policy về sau không gửi packet thừa.
6. Nếu cần thưởng theo lượng thay đổi DS belief thay vì số entry mới, phải xác định đơn vị và hiệu chuẩn hệ số; reward hiện tại đã đổi MDP nên checkpoint/pilot V361 không đồng nhất với V362.

## 7. Tái hiện

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v362_gcs_novelty_antispam.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v356_g07_source_gate.py
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v353_full_flow_gate.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

**Phạm vi kết quả:** GCS duplicate DATA reward fix trên Warp **CPU**. `G12` vẫn **PENDING**, không tự bật Vast/Kaggle hay phát sinh GPU thuê.
