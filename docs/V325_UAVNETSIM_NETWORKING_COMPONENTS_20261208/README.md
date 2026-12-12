# V325 — Source networking coverage: UavNetSim gốc + Warp + mở rộng kịch bản

**Ngày:** 08/12/2026 (Asia/Ho_Chi_Minh). **Nhánh:** `experiment/v325-networking-full-source-coverage-20261208`, kế thừa V324 `98a11cd`. **Source:** UavNetSim `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`. Không sửa upstream hoặc `main`; không dùng Vast hay GPU ở lượt kiểm toán này.

## Quy tắc chọn mã nguồn

UavNetSim **đã có** A2A, CCA/SINR/phát frame, chọn channel 1/6/11, CSMA/CA, queue + retry, DATA/ACK nguồn, DSDV và HELLO, LoS polygon + terrain, metric PDR/delay/throughput. Những phần này **phải dùng source UavNetSim làm chuẩn**, rồi port nguyên tắc/công thức sang Warp. Không thể trực tiếp gọi Python/SimPy trong kernel CUDA chạy đồng thời 1.024 môi trường, nên port Warp được kiểm thử differential so với source, chứ **không phải** thay bằng giao thức tự nghĩ ra.

UavNetSim tại pin này **không có class trạm GCS cố định** và không có cảm biến Pd/Pf, Dempster–Shafer evidence grid, pending-watermark/E2E ACK DS, hoặc radio-blackout region. Chúng là **ứng dụng/kịch bản mới**, không thể tìm một hàm UavNetSim sẵn có rồi gọi giả.

## Ma trận lựa chọn

| Thành phần | Source | Quyết định | Lý do / hạn chế |
|---|---|---|---|
| **PHY, SINR, CCA, overlapping frames** | `phy/channel.py`, `phy/phy.py` | **Port source sang Warp** | Source SimPy CPU không chạy trực tiếp trong CUDA; source `Channel._evaluate`/`is_busy_for` làm oracle |
| **802.11b 1/6/11** | `allocation/channel_assignment.py` | **Port source** | Chỉ nhiễu nếu `abs(channelA-channelB)<5`. Warp SplitMix64 ≠ Python MT19937 cùng seed |
| **CSMA/CA, DIFS/SIFS/CW/ACK/retry** | `mac/csma_ca.py`, `entities/drone.py` | **Port source** | Source coroutine và Resource(1), GPU sử dụng scheduler hữu hạn; V324 đã sửa sai lệch backoff 8µs |
| **DSDV, HELLO, waiting_list, relay** | `routing/dsdv/*.py` | **Port DSDV nguồn** | Queue32, seen1024, attempt512 bounded trên GPU, không phải Python-unbounded |
| **A2A/LoS/building** | `phy/a2a.py`, `phy/sionna_rt.py::A2AChannelModel`, `scene/airspace.py` | **Giữ phép tính nguồn** | 10 rectangle là polygon 4 đỉnh; flat terrain. Không cần tự thay rooftop/RT khác khi chọn baseline A2A |
| **GCS cố định** | Không có class chuyên biệt | **Tự bổ sung node radio #6** | GCS cần DS fusion, đứng yên, không có động cơ; vẫn dùng PHY/MAC/DSDV nguồn |
| **Anten GCS 1,5 m** | A2A nhận endpoint XYZ, không định nghĩa GCS | **Ablation** | GCS logic `(0,0,0)`; radio z1,5; không phải source default hay A2G measured channel |
| **Blackout chồng building** | Airspace nguồn có building/terrain, không có radio-blackout | **Overlay scenario** | Nếu endpoint nằm trong blackout, link gain=0; giả định thực nghiệm riêng |
| **Pd/Pf + evidence DS + target** | Không có trong UavNetSim | **Ứng dụng Zhang/DS** | UavNetSim tạo DATA tổng quát, không cảm biến target, không fusion DS |
| **Packet payload DS** | `entities/packet.py` + header nguồn | **Extension trên packet source** | 12B app header + 8B/DS record (≤62). Không gọi dữ liệu này là payload UavNetSim default |
| **Hop ACK** | `Dsdv.packet_reception` tạo `AckPacket` và PHY unicast sau SIFS | **Giữ source** | V323 mở 8 ACK PHY đồng thời/radio, giới hạn fail-closed |
| **E2E ACK/DS watermark** | Không có contract DS | **Ứng dụng bổ sung** | GCS merge ≠ UAV đã nhận ACK. Mất ACK vẫn giữ pending, tránh giả nhận thành công |
| **PDR/E2E delay/hops** | `simulator/metrics.py` | **Dùng định nghĩa packet nguồn và metric DS riêng** | Packet PDR khác tỉ lệ ô DS xác nhận tại GCS |
| **TDMA/ALOHA/Greedy** | Source có các module | **Không chọn** | Kịch bản đã chọn DSDV+CSMA/CA; switching phải là ablation độc lập |
| **Sionna RT và địa hình DEM** | `phy/sionna_rt.py`, `scene/terrain.py` | **Chưa bật** | Scene 1km² phẳng, A2A là model nguồn đã chọn; RT ngoài đòi tài nguyên, terrain khác bài toán |
| **Mobility/energy** | `mobility/`, `energy/energy_model.py` | **Không dùng để thay action RL** | Zhang force-action, sensing reward là thành phần khoa học mới; RF airtime vẫn chịu source protocol |

**HELLO đang dài hơn source:** nguồn **90B/360µs**, hiện **110B/440µs** (thêm 20B peer pose/velocity để Actor `zhang_eq26_footprint95` nhận quan sát). `enable_peer_dissemination=false` là tắt chuyển *evidence DS ngang hàng*, không có nghĩa tắt HELLO lân cận. Nếu muốn HELLO 90B thuần source, cần ablation **đồng thời** cả Actor/observation, không được bỏ 20B một mình.

## Bằng chứng CPU đã thực hiện

- Script `scripts/gpu/audit_v325_source_network_components.py` xuất inventory **12 nhóm** từ source gốc + scenario đang dùng (3 kênh, 8 ACK sidecars/radio). Nó sửa lỗi diễn giải của báo cáo V314 (vốn mô tả V313 một kênh và một ACK).
- `tests/test_v325_blackout_building_gcs.py`: source `Airspace.has_line_of_sight` + `phy.a2a.path_gain` được đối chiếu với Warp cho **10 building, 3 blackout, overlap building/blackout, 6 UAV và GCS anten1,5m**, **PASS CPU**. Link nằm trong blackout gain=0 bởi policy riêng, không phải LoS source.
- `tests/test_v325_ds_e2e_ack_blackout.py`: GCS nhận evidence, nguồn chưa tăng DS watermark; sau khi gain radio toàn mạng 0, E2E ACK không đến → pending giữ nguyên; chỉ ACK thực sự tới mới cập nhật, ACK trùng không tăng hai lần, **PASS CPU**.
- `tests/test_v325_source_network_components.py`: khóa khác biệt source-vs-experiment, HELLO và giới hạn cap, **PASS CPU**.
- Kế thừa V324: 128 CCA cases, 64 SINR timelines, 50 source-vs-Warp MAC seed traces, CPU MATD3 64×5 và 256×2; đã PASS. Kết quả cụ thể của lượt tổng hợp được lưu vào `evidence`.

## Những vấn đề vẫn CHƯA chứng minh xong

| Ưu tiên | Vấn đề | Phương án |
|---|---|---|
| **P0** | SimPy callbacks cùng timestamp, quyết định buffer/ACK/retry và Warp event ordering chưa chứng minh tương đương mọi lịch | Differential trace/source-oracle nhiều seed và có kiểm tra tình huống đặc biệt. Không nói “100% source parity” |
| **P0** | Source ACK/queues có thể unbounded; Warp ACK8/radio, FIFO32, seen1024, attempt512 | Luôn **fail closed** khi đầy; phải đo số ca tràn trên GPU rồi mới quyết định redesign/bounded capacity |
| **P1** | RNG source per-node MT19937 khác SplitMix64 GPU | So sánh bằng channel/packet schedule đầu vào giống hệt hoặc đánh giá thống kê; cùng seed không bảo đảm cùng trace |
| **P1** | GCS dùng baseline A2A chưa được đo là kênh A2G 2,4GHz, terrain mesh chưa bật | Giữ source A2A làm baseline; thêm A2G/terrain chỉ như ablation rõ nguồn khi cần |
| **P1** | App DS và E2E ACK không có original oracle | Dùng test invariant riêng: no phantom ACK, GCS ledger monotonic, retries/duplicates idempotent |
| **P1** | GPU V325 chưa chạy | Chỉ khi có GPU được cấp sẵn, chạy `scripts/gpu/audit_v326_gpu_final.py` và kiểm tra CUDA/VRAM/stack/overflow |
| **P2** | HELLO +20B, GCS radio anten 1,5m, no-network overlay là extension | Công bố đầy đủ trong phương pháp và thử nghiệm sensitivity |
| **P2** | Source network PDR khác DS GCS coverage; `ds_aoi_eta=0` trong scenario | Xuất metric riêng; không âm thầm đổi AoI decay của frozen experiment |

**Không được kết luận:** source equivalence tuyệt đối, GPU PASS V325, hội tụ MATD3 20.000 episode. V323 từng chạy CUDA 1.024env×1.000steps, không overflow nhưng chỉ 5.120/20.000 episode; không phải full training.

## Lệnh sử dụng

```bash
git submodule update --init
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python scripts/gpu/audit_v325_source_network_components.py --output /tmp/v325_source_policy.json
python -m pytest -q tests/test_v325*.py --disable-warnings
python scripts/gpu/audit_v324_cpu_source_fullflow.py --envs 64 --steps 5 --output /tmp/v325_cpu_flow.json

# Chỉ sau khi có GPU cấp sẵn, không bật/thuê Vast:
python scripts/gpu/audit_v326_gpu_final.py --output-dir /tmp/v325_gpu \
  --world-device cuda:0 --learner-device cuda:0 --steps 1000
```

**SELF-REVIEW:** cùng AI tự triển khai và tự kiểm toán; không có reviewer độc lập. Các phép differential trong finite/sample conditions không phải chứng minh tổng quát.
