# V152 — TX power và Relay tùy chọn qua config (29/11/2026)

V152 là nhánh **additive** dựa trên V151. **Không chỉnh sửa kịch bản V103, learner canonical, runner V151 hoặc process Vast đang training.** Mặc định hai tính năng mới đều OFF.

## 1. Chọn action bằng YAML

File chính: `configs/actions/v152_choose_actions.yaml`.

```yaml
schema_version: v152_optional_actions_v1
backend: warp
seed: 44
movement_xy: true
tx_power:
  enabled: false
  fixed_w: 0.1
  min_w: 0.05
  max_w: 0.4
relay:
  enabled: false
  semantics: learned_peer_destination
```

Hai trường `tx_power.enabled` và `relay.enabled` là các boolean YAML true/false. Khi cả hai false và backend warp, `v152_dispatch.py` **ủy quyền cho V151** (XY-only, 20k episodes, H1000, seed44, E1024/B2048/U4/R500k). Nếu bật bất kỳ trường nào, đổi `backend: cpu` để chạy smoke/test CPU. Nếu cố bật trong Warp, profile **fail-closed** bằng NotImplementedError, không tự ý xóa action.

Các profile mẫu:
- `configs/actions/v152_xy_baseline.yaml`: XY2; TX cố định 0.1W; communication cố định như V103; Warp.
- `configs/actions/v152_xy_power_cpu.yaml`: XY2 + power1 continuous, P trong 0.05–0.4W; CPU.
- `configs/actions/v152_xy_peer_cpu.yaml`: XY2 + lựa chọn PEER rời rạc; CPU.
- `configs/actions/v152_xy_power_peer_cpu.yaml`: XY2 + power1 + lựa chọn PEER; CPU.

**Quan trọng:** 0.05–0.4 W là ứng viên khảo sát, KHÔNG phải khoảng công suất đã hiệu chuẩn bằng PHY. Trước thí nghiệm chính cần đo direct GCS connectivity, interference, SINR, PDR, delay, số hop và cost nguồn.

## 2. Chính xác action có nghĩa gì?

| Profile | Continuous actor output | Discrete action | Ai học routing? |
|---|---|---|---|
| XY | `[a_x, a_y]` | Không học — fixed event-driven compact3 | HELLO/DV |
| XY+Power | `[a_x, a_y, a_p]` | Không học — fixed event-driven compact3 | HELLO/DV |
| XY+Peer | `[a_x, a_y]` | Actor chọn trong 0 HOLD, 1..5 PEER, 6 GCS | HELLO/DV GCS next-hop; actor chỉ học đích chia sẻ |
| XY+Power+Peer | `[a_x, a_y, a_p]` | Actor chọn HOLD, 1..5 PEER, 6 GCS | HELLO/DV GCS next-hop; actor chỉ học đích chia sẻ |

`a_p \in [-1,1]` được decode bằng `P = Pmin + (a_p + 1)/2*(Pmax-Pmin)`.

**Không được nhầm:** `learned_peer_destination` trong V152 là action chọn một UAV để **gửi/đồng bộ evidence**, có thể được chuyển tiếp qua data-mule; nó **KHÔNG** thay đổi `route_hop[e,u,GCS]` hay học *packet next-hop routing to GCS*. Vì vậy không khẳng định V152 đã triển khai learned routing/relay next-hop như bài JTFR. Muốn học next-hop thật phải thiết kế thêm action, route validity/TTL, queue semantics, loop prevention và GPU kernel.

Với 6 UAV, `per_peer` có 7 lựa chọn: 0 HOLD, 1..5 ánh xạ tới 5 UAV *khác mình*, 6 tới GCS. Test kiểm chứng mapping exclude-self cho tất cả UAV.

## 3. Chạy lựa chọn cấu hình

Từ root repo trên Ubuntu (có PyTorch + NumPy + PyYAML):

```bash
# xem mặc định OFF; chỉ hiện plan, KHÔNG training
python scripts/experimental/v152_dispatch.py --offline-ok

# test một bước CPU thực, MATD3 và MASAC (không training 20k)
python scripts/experimental/v152_dispatch.py \
  --config configs/actions/v152_xy_power_peer_cpu.yaml \
  --algorithm both --smoke

# xét riêng TX power MATD3
python scripts/experimental/v152_action_switch.py \
  --config configs/actions/v152_xy_power_cpu.yaml --algorithm matd3 --smoke

# chính thức chỉ baseline OFF/warp được chuyển cho V151 khi explicit --execute
python scripts/experimental/v152_dispatch.py --algorithm both --execute --offline-ok
```

Với config ON/CPU, `v152_dispatch.py --execute` **từ chối**. Đây là trạng thái trung thực: learner và môi trường CPU đã qua kiểm thử từng bước/update nhưng chưa có runner benchmark 20k episode cho config này.

## 4. Kết quả code và kiểm thử thực

- Tạo `uav_network/algorithms/baselines/v152_canonical_power.py` theo generator có SHA pin từ canonical, continuous3, fixed rule-based MAC (không lén học categorical comm).
- Bật Relay: tái sử dụng `HybridMATD3`/`HybridMASAC` đã hỗ trợ `per_peer` mask7 và `continuous_dim=2 hoặc 3`.
- Chọn backend CPU: tái sử dụng `ZhangXue7NodePacketEnv` + `step_from_policy_action` để decode power theo UAV và gửi packet thực qua CPU PHY/MAC.
- `tests/test_v152_optional_actions.py`: **28/28 PASS**, gồm cấu hình bốn profile, type/bounds, fail-closed Warp, chọn peer loại trừ self, sáu phép thử CPU real environment (MATD3/MASAC x ba profile), sáu optimizer probes (MATD3/MASAC) và SHA baseline.
- `audits/v152/logs/*.json`: kết quả action theo UAV và công suất giải mã; không phải training metrics/convergence.
- Frozen SHA canonical: `b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`; V103 `3fcfe434b35c29310835c2aa99f982a96c4af58375dc5e916e1e4d017a832fc5`.

## 5. Những việc **chưa làm**, bắt buộc trước khi bật GPU

1. `mission_v79.py:from_scenario` từ chối `enable_tx_power_control=True`; `step()` yêu cầu action `(E,6,2)` và compact3 destination. Cần thay ABI đúng 3D + per_peer, không sửa thẳng V103.
2. Warp MAC `events_v67.py`/ `mac_v67.py` dùng **scalar `tx_p`**, kể cả RX power, interference, CCA, ACK. Phải chuyển sang **per-radio power** trong event kernel và đồng bộ PA energy, không chỉ viết GPU buffer `tx_power_w`.
3. Learned *GCS packet next-hop* routing chưa có; chọn PEER ở CPU không có nghĩa cập nhật bảng HELLO/DV. Cần loop guard, valid/expired-route masks, ACK/E2E and TTL policy, kiểm soát forwarding.
4. Replay/action ABI của V151 hardcode XY2 + compact3, critic phải đổi dimensions, mask phải đúng 7 loại và checkpoint không thể load nhầm.
5. GPU CPU parity, stochastic packet contention, safety, high-power direct-GCS reachability và multi-seed ablation chưa chạy. Chỉ định nghiên cứu CPU exploratory là phù hợp, không dùng số liệu đó làm kết quả Q1.

**Không có V152 training nào được khởi chạy trên Vast. V151 vẫn là baseline hiện hành; không thay đổi job hoặc checkpoint.**
