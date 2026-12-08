# V344 — Hybrid MATD3 full-action: di chuyển + HELLO power + DATA power + recipient

**Nhánh:** `experiment/v344-joint-hello-data-power-matd3-20261208`, từ V343. V336→V343 giữ nguyên trong các nhánh riêng.

## Kiến trúc

- **One integrated CTDE hybrid MATD3**, không có hai learner đánh lừa gọi là joint. 6 Actor cục bộ MLP(256,256 ReLU), mỗi Actor 12 đầu ra: continuous `(ax, ay, P_HELLO, P_DATA)` 4D normalized + 8 categorical logits cho SILENT/UAV0..UAV5/GCS. Hai loại công suất độc lập trong `[0.025,0.5]W`, snapshot từng frame trong PHY/MAC, ACK vẫn 0.1W. DATA payload thật chứa DS evidence/target, peer forward/mule.
- Observation **95D** cục bộ = 85D Zhang DS+obstacle+HELLO110 decoded neighbor/cache+TTL + 2D normalized *previous own* `(P_HELLO,P_DATA)` + 8D valid recipient mask lấy từ bảng DSDV/HELLO và dirty evidence. Không dùng simulator peer ground truth vào Actor.
- Centralized critics per agent, **6 twin Q pairs**, Q input per 6 agent = joint observation `6×95=570` và joint action `6×(4+8)=72`, tổng input `642`. Delayed TD3 policy update=2, clipped double-Q targets min, target-policy smoothing *chỉ 4 continuous dim*, categorical target mask hard argmax, soft target tau0.005, gamma0.99, lr3e-4, ST Gumbel-Softmax differentiable categorical. Vì có discrete actions đây là hybrid MATD3 experimental, **không phải MATD3 vanilla hay triển khai BenchMARL gốc**.
- Hệ thống PHY: per-frame `P_DATA` ảnh hưởng cả desired, interference, CCA/SINR; HELLO riêng, direct ACK/MAC ACK/network ACK fixed power, retries và source provenance. Reward pilot `mission + 2*GCS_deliveries + 0.2*PEER_deliveries - 10*actual_radio_TX_energy_j - 0.02*MAC_retries`. Radio TX energy = 1W baseline×actual TX airtime + HELLO power correction + DATA power correction; **RX/IDLE chưa tính**.
- Sources: `uav_network/algorithms/baselines/hybrid_matd3_v344.py`, `scripts/gpu/train_joint_hybrid_v344.py`, `tests/test_v344_joint_hello_data_power.py`.

## CPU 3-seed pilot — 16 env × 18 bước, 15 TD3 updates/seed

| seed | GCS DATA received | Peer DATA received | HELLO frame generated | mean P_HELLO | mean P_DATA | UAV TX radio energy (J) | MAC retries |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 43 | 238 | 1.136 | 4.075 | 285,1 mW | 273,7 mW | 7,1142 | 227 |
| 44 | 222 | 1.208 | 4.032 | 258,9 mW | 258,9 mW | 6,9848 | 257 |
| 45 | 139 | 1.219 | 4.198 | 265,5 mW | 261,4 mW | 6,9683 | 266 |

Mỗi seed có **zero MAC overflow**, finite critic/actor losses và DATA thật đến peer/GCS. Không có bằng chứng chính sách đã hội tụ/chất lượng vượt baseline; GCS PDR cutoff còn unfinished packets. Policy/critic còn rất nonstationary và reward scale cao, cần ablation và reward normalization trước khi công bố.

## Test & reproduce

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v344_joint_hello_data_power.py
/home/aduy/miniconda3/bin/python scripts/gpu/train_joint_hybrid_v344.py \
 --envs 16 --steps 18 --seed 44 --batch-size 32 --learning-starts 3 \
 --updates-per-step 1 --epsilon 0.4 --output /tmp/v344_joint_seed44_e16s18.json
```

6/6 V344 tests PASS, bao gồm ST Gumbel head DATA recipient và **P_DATA head output row gradient != 0** và mask fail-closed; full V344→V336 + upstream network **131 PASS, 6 CUDA SKIP**. 100x solo risk-based self-review train audit PASS. Không có NVIDIA CUDA driver trên host, chưa chạy CUDA parity hoặc full20K episodes và không tạo checkpoint.

## Còn lại

1. **RX/IDLE/CCA radio power** chưa tính và thiếu tham số hardware thật.
2. CUDA Warp parity (không có GPU driver), long-run full training env1024×20K episodes×1000, replay500K/batch2048/U4. Workload này không thể coi là hoàn thành từ pilot CPU 16env18steps.
3. So paper/BenchMARL/uavNetSim phạm vi cụ thể và ablation cho hybrid policy, reward sensitivity/multi-topology/network failure, peer collision safety, final uncertainty/PDR/AoI và energy tradeoff.
