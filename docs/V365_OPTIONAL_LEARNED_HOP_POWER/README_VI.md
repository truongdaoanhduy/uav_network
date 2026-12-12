# V365 — Tùy chọn Actor chọn người nhận *hop kế tiếp* và học riêng P_HELLO/P_DATA

Ngày: 2026-12-09. Nhánh: `experiment/v365-optional-learned-hop-power-20261209`. Baseline: V364 `60dcb24ca8b873bbdaf1135a25ca196ac6f50f88`.

## 1. Tóm tắt phạm vi — tránh nhầm với DSDV/MAQMIX

**Có code và chạy được trên real Warp CPU network/DS/HybridMATD3. Chế độ này mặc định TẮT và không thay đổi bản V364 đang dùng.** Toàn bộ thay đổi là **file mới**:

- `scripts/gpu/one_hop_world_v365.py`: class/factory, action receiver mask từ HELLO thật, chặn DATA tự động dùng hop trung gian của DSDV.
- `scripts/gpu/train_one_hop_power_v365.py`: runner riêng, hybrid MATD3 chọn XY, P_HELLO, P_DATA, receiver8; thưởng Zhang MAX Eq27/28 + GCS/peer MAX-count delta, energy/retries.
- `configs/v365_optional_hop_power.json`: cấu hình riêng với `"enabled": false` mặc định.
- `tests/test_v365_optional_one_hop_power.py`: kiểm chứng source isolation, mask/direct neighbor, active routing guard, thật 2-hop-as-2-decisions, powers, replay, update và fixed control.
- `docs/V365_OPTIONAL_LEARNED_HOP_POWER/*.json`: logs thật chạy CPU từ source có SHA.

**Ý nghĩa:** Actor của từng UAV chọn **đích nhận DATA trực tiếp ở hop hiện tại**, không phải chọn đích cuối toàn mạng. Khi UAV B nhận thành công DATA từ A, B *hợp nhất DS gốc A* vào ledger của B. B có thể quyết định gửi một DATA ứng dụng **mới ở bước tiếp theo** đến C/GCS. Packet đã đến B **không** được tự động chuyển tiếp tiếp bởi DSDV. Nếu B không quyết định gửi nữa, bằng chứng nằm ở B. Đây là **application-layer, store-and-forward dưới dạng DS ledger**, không phải **per-packet L3 reinforcement-learning router** giống MAQMIX trong paper Ding; không được tuyên bố đã bỏ hoàn toàn DSDV.

## 2. Full action & non-oracle observation

Mỗi UAV điều khiển:

```text
a_i = (force_x, force_y, P_HELLO_W, P_DATA_W, receiver_code)
receiver_code = 0 SILENT, 1 UAV0, 2 UAV1, 3 UAV2,
                4 UAV3, 5 UAV4, 6 UAV5, 7 GCS
P_HELLO, P_DATA: 0.025 .. 0.50 W (continuous; independent heads)
```

`HybridMATD3V344`: 6 actor độc lập 95D, twin centralized critics, ST Gumbel-Softmax categorical recipient, delayed actor. Categorical head **chọn receiver một-hop** thay vì ứng dụng chọn GCS cuối rồi DSDV định tuyến; 95D vẫn bao gồm learned, non-oracle HELLO110-decoded peer telemetry + age/distance, local Zhang DS MAX, radio power memory, mask8. Giá trị CSI/gain của simulator **không** được đưa thẳng làm observation.

**Chọn receiver chỉ khi** đã có HELLO từ receiver **thực sự giải mã thành công**, chưa quá hạn 2 giây, DSDV báo chính nó là **hop trực tiếp** (`route_hop=receiver`, `route_dist=1`, route fresh), radio còn hoạt động, receiver khác self và ledger có DS chưa chia sẻ. Route tới GCS qua 2 hop **không cho phép** chọn `GCS` là receiver ở V365; Actor phải chọn một UAV trực tiếp, rồi UAV đó chủ động quyết định tiếp. Cấu hình HELLO interval 0.5 s vẫn fixed từ source UavNetSim.

### Chặn DSDV tự động chuyển tiếp DATA ngoài action của Actor

V364 có cơ chế DSDV có thể đổi next-hop giữa lúc Actor ra lệnh và lúc MAC bắt đầu gửi. V365 dùng **một kernel riêng** `_forbid_unselected_intermediate_relay_v365` tại hook **sau ứng dụng inject DATA / trước PHY-MAC events**, đánh dấu tất cả radio không phải receiver đã chọn là **forbidden relay** trong packet's existing `q_visited` bitmap. Legacy `events_v67` vốn chỉ enqueue DATA sang hop trung gian nếu bit của node đó chưa được đánh dấu. Nếu route DSDV đổi sang trung gian không được chọn, packet bị từ chối relaying; ACK, TTL, origin, DATA nội dung và power đều giữ logic cũ.

Test âm tính thật: UAV0 có HELLO trực tiếp tới GCS và chọn code7; sau injection, cố tình ép DSDV đổi route thành UAV0→UAV1→GCS **trong scheduler thật**. `q_visited` ở queue đã được chốt, UAV1 không được tự động tiếp nhận để relay, `stats_gcs=0`, GCS không nhận dữ liệu UAV0. Tình huống chặn này **có thể làm tăng** `stats_loop` do legacy events code dùng chung counter visited/loop; thống kê này không còn chỉ biểu diễn loop vật lý trong opt-in V365.

Tại V365 **vẫn giữ DSDV/HELLO** làm discovery/route trực tiếp và hỗ trợ ACK/control plane. Bỏ hết DSDV đòi thiết kế lại queue, forwarding theo từng packet, timed decision, loop/TTL policy, ACK và các test equivalence; chưa làm trong tính năng này.

**Chú ý lỗi đo đã sửa:** `stats_gcs_hops_v312` tính UavNetSim upstream TTL và **bao gồm MAC retry attempts**, không phải metric chính xác để kết luận số hop vật lý. Vì vậy không lấy so sánh `stats_gcs_hops == packets` làm bằng chứng single-hop; phải dùng invariant queue/destination, forced-route-change và experiment UAV0→UAV1→GCS.

## 3. Cơ sở công suất từ paper — không đồng nhất tùy tiện

| Nguồn | TX RF watts | Có học TX không? | Liên hệ V365 |
|---|---|---|---|
| Ding et al. 2022, IEEE TVT, DOI `10.1109/TVT.2022.3182335`, Table II | UAV **0.03 W = 30 mW**, GU **0.01 W** | **Không** học power; học hướng bay, băng tần và next-hop | 30mW **nằm trong** [25,500]mW V365; kịch bản GU/BS khác DS search |
| Li et al. 2024, IEEE TCOM, DOI `10.1109/TCOMM.2024.3409561`, simulation | Relay power **{0,25,50,75,100} mW** | **Có**, cùng quyết định forward hay không | Head V365 liên tục, [25,500]mW; `SILENT` chọn 0 truyền, không phải power=0 trong active head |
| Li et al. 2024, thử hardware Raspberry Pi/802.11n | Max **10mW** trong thí nghiệm phần cứng; KHÁC bảng mô phỏng | Có liên quan forward+power; không được nhập nhằng hardware/sim | Không suy ra V365 hardware power từ kết quả paper |
| Ayub et al. 2022, IEEE Access, DOI `10.1109/ACCESS.2022.3170066` | Chưa xác minh chính xác bảng W | RL học **HELLO interval** (AODV/OLSR vẫn định tuyến), không phải P_HELLO | V365 giữ HELLO interval **0.5 s** cố định, học **P_HELLO riêng** |
| Pinned UavNetSim baseline trong repo | **0.10 W = 100mW** | Cố định | V365 có `fixed_100mw` eval-only |
| **V365** | **P_HELLO, P_DATA mỗi cái 0.025–0.50 W** | **Hai head học độc lập** trên HybridMATD3 | Giữ dải V364, ACK fixed100mW; energy PA TX airtime thực, RX/idle có accounting |

Thông số RADIO RX/IDLE của thí nghiệm **0.25/0.20 W** là giả định config, không phải giá trị suy ra từ Li/Ding/Ayub.

Tham khảo paper và tác giả: [Ding et al. (IEEE TVT)](https://doi.org/10.1109/TVT.2022.3182335); [Li et al. (PDF từ trang tác giả)](https://yongjinliu.github.io/files/2024_Reinforcement_Learning_based_Energy-Efficient_Fast_Routing_for_FANETs.pdf); [Ayub et al. (IEEE Access)](https://doi.org/10.1109/ACCESS.2022.3170066).

## 4. Bằng chứng chạy thực tế

### Real Warp CPU network, learned both powers

| Thí nghiệm | Env | Steps | Seed | Batch | Optimizer updates | GCS DATA packets | Peer DATA packets | P_HELLO trung bình | P_DATA trung bình | UAV radio energy (J) | MAC overflow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot | 64 | 12 | 44 | 128 | **40** | 381 | 2,408 | .2755 W | .2663 W | 936.13 | **0** |
| Pilot | 64 | 12 | 43 | 128 | **40** | 550 | 2,331 | .2874 W | .3041 W | 937.69 | **0** |
| Stress | 256 | 20 | 44 | 1024 | **68** | 3,123 | 12,022 | .2689 W | .2999 W | 6,243.61 | **0** |

Source JSON lưu thêm số packet HELLO, GCS/peer MAX information gains, MAC retry, reward và SHA của 4 file source. Trong stress 256×20, tạo **5,120 transitions** nhưng replay pilot lưu **tối đa 4,096**; có 68 updates, finite losses. Chưa phải 500k/1M replay hoặc 20k episodes.

### Fixed 100mW reference

`4 env×12 steps`, seed44, **P_HELLO=P_DATA=0.10 W**, 25 GCS packets, 205 peer packets, 672 HELLO, radio energy 58.22 J, không overflow, **0 optimizer updates**. Đây là **evaluation-only control**; cố dùng `fixed_100mw` với `updates_per_step>0` sẽ báo lỗi thay vì giả như đã học power fixed đúng từ critic. Không so giá trị energy 4 env và 64 env như cùng quy mô.

### Thử nghiệm đường hai lần quyết định

Sử dụng **real** Warp PHY/MAC và DATA codec với seed44, không tạo packet trực tiếp bằng tay:

1. HELLO được truyền và decode, mở mask one-hop.
2. UAV0 chọn receiver `UAV1`, nhận DATA; ledger UAV1 hiện **7 ô DS origin0**, GCS chưa nhận `origin0`.
3. Ở **bước mới**, UAV1 chọn `GCS`; GCS sau đó có **7 ô DS origin0**.
4. Không UAV nào chọn gửi nữa → không phát thêm DATA ứng dụng.

Các phép thử kiểm cả nguồn gốc bằng chứng, route đa hop bị mask, HELLO mất hạn, power bounds, action ABI95 và forced DSDV route change.

## 5. Cách bật/tắt (không động tới baseline V364)

Mặc định **KHÔNG dùng** V365 khi chạy `scripts/gpu/train_joint_radio_v345.py`. File `configs/v365_optional_hop_power.json` có `"enabled": false` và chỉ được đọc khi **gọi trực tiếp script V365 với `--config`**.

Bật chủ động:

```bash
# Giữ nguyên bản config mặc định; tạo bản copy để bật
cp configs/v365_optional_hop_power.json /tmp/v365_run.json
python - <<'PYCODE'
import json
p='/tmp/v365_run.json'
c=json.load(open(p));c['enabled']=True
json.dump(c,open(p,'w'),indent=2)
PYCODE

export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python scripts/gpu/train_one_hop_power_v365.py \
    --config /tmp/v365_run.json --output /tmp/v365_run_result.json
```

Hoặc gọi script tùy chọn trực tiếp (chính việc gọi script là lựa chọn bật V365):

```bash
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python \
    scripts/gpu/train_one_hop_power_v365.py \
    --envs 64 --steps 12 --batch 128 --updates-per-step 4 --power-mode learned_both
```

Để so fixed power:

```bash
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python \
    scripts/gpu/train_one_hop_power_v365.py \
    --envs 4 --steps 12 --updates-per-step 0 --power-mode fixed_100mw
```

Không dùng `--config` của V365 với V364. Không cho `enabled=false` chạy qua CLI `--config`, fail-closed; `power_min_w/max_w` cũng phải đúng thật với kernel. Bộ test:

```bash
PYTHONPATH=research/zhang_xue/src:. /home/aduy/miniconda3/bin/python -m pytest -q tests/test_v365_optional_one_hop_power.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```

## 6. Trung thực về các hạn chế

- **Chưa thay DSDV thành full asynchronous agent-per-packet routing**: đây là ứng dụng chọn người nhận **hop hiện tại** và peer chọn tiếp ở **tick sau**. DSDV vẫn là discovery/control-plane/routing info, đã có forced route-change guard cho DATA. Không tuyên bố tương đương paper MAQMIX của Ding.
- **Chưa học HELLO interval**, fixed .5s. **Chưa thêm vector CSI/SNR đo từ packet** vào Actor; hiện có 35D decoded HELLO pose/age/distance và mask định tuyến. Việc thêm CSI nên là một ablation riêng để tránh rò rỉ channel gain oracle.
- **Không tự động bật mode mới** và **không sửa production V364**. Chỉ file mới, không mở lại G01–G11. Nhánh V364 được giữ nguyên cho baseline công bằng.
- **Chưa CUDA parity, chưa long training hay proof convergence**. Mạng cố định seed; chưa có nghiên cứu độ nhạy hệ số reward GCS/peer, correlation sensor, false confirmations, power saturation hoặc mạng mất kết nối lâu.
- **Không so sánh return V364 với V365 trực tiếp** như cùng MDP: action destination semantics đã thay đổi. Cần re-train/eval cùng seeds rồi đo true GCS information/time-to-delivery, PDR, radio energy, queue, stale peer, frequent HELLO.
- **`stats_loop` ở V365** có thể tăng vì **chặn relay tự động không được Actor chọn**, không chỉ do vòng lặp thật; phải dùng metric tách riêng nếu đưa vào reward/đánh giá.
- Tính năng chỉ có **CPU pilot**; G01–G11 SHA/fullflow khóa cũ vẫn phải verify, G12 `PENDING` do thiếu GPU và train 20k. Không tự thuê Vast/Kaggle.
