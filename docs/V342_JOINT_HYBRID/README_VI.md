# V342 — Hybrid MATD3 học đồng thời di chuyển, công suất HELLO và người nhận DATA

**Nhánh:** `experiment/v342-joint-hybrid-matd3-20261208`, phát triển V341. Giữ nguyên các nhánh V336–V341.

## Pipeline và identity khoa học

- V341 world thực: MAC/PHY A2A 802.11b, DSDV, HELLO110 receiver-local telemetry, DS peer dissemination, data mule và explicit DATA recipient mask.
- Actor nhận **93D** cục bộ = 85D V339 + 8D `mask(recipient)` có nguồn DSDV/HELLO TTL/dirty. Không dùng thật vị trí UAV khác (ngoài vị trí receiver chính nó). Actor xuất **11** logit/thành phần: continuous XY2 + `P_HELLO` normalized1 + logits DATA recipient8 (`0=SILENT`, `1..6=UAV0..5`, `7=GCS`). Power map thực `(norm+1)/2*(.5-.025)+.025 W`. DATA/ACK vẫn cố định 0.1W.
- 6 Actor MLP 256/256 ReLU riêng; 6 cặp centralized critics Q1/Q2 input `6*(93+3+8)=624` (joint obs558 + joint continuous/categorical66); target-policy smoothing chỉ trên 3D continuous, categorical target argmax có mask, TD3 double-min clipped Q, actor delay2, Polyak `.005`, gamma `.99`, Adam `.0003`.
- Categorical hybrid được tối ưu bằng **straight-through Gumbel–Softmax** trong bước cập nhật actor, còn thực thi hành động **hard integer** do Actor chọn, qua `resolve_recipient8_v341` trước inject. Actor i thay đổi duy nhất action i trong Q gradient; 5 agent còn lại giữ nguyên replay. Đây **không phải MATD3 vanilla** (MATD3 gốc action continuous), và cũng **không đồng nhất BenchMARL MADDPG**; thành phần rời rạc là biến thể nghiên cứu cần ablation.
- Reward pilot `r=mission_Zhang_no_shield + 2*GCS_deliveries +0.2*peer_deliveries -10*actual_TX_radio_joules -0.02*real_MAC_retries`. `actual_TX_radio_joules` là airtime radio UAV + V337 HELLO PA correction, **không** tính RX/IDLE hay GCS radio. Time-limit truncation không bị dùng nhầm `terminated` để cắt Bellman.
- Code: `uav_network/algorithms/baselines/hybrid_matd3_v342.py`, `scripts/gpu/train_joint_hybrid_v342.py` và `tests/test_v342_joint_hybrid_matd3.py`.

## Thực nghiệm CPU thật (mỗi seed 16 env × 18 bước, 15 TD3 updates)

| Seed | GCS DATA delivered | PEER DATA delivered | HELLO offers | DATA decisions non-SILENT | P_HELLO trung bình | Radio UAV TX (J) |
|---|---:|---:|---:|---:|---:|---:|
| 43 | 260 | 1.121 | 4.088 | 1.386 | 255,17 mW | 5,306 |
| 44 | 243 | 1.221 | 4.167 | 1.476 | 262,53 mW | 5,738 |
| 45 | 169 | 1.209 | 4.483 | 1.395 | 256,61 mW | 5,776 |

Ở seed44, số lần actor chọn đích GCS=244, peer=1.232, SILENT=252; **delivered** tới GCS243 và peer1221. Đây chỉ là demo pipeline, chưa khẳng định học tốt, policy hội tụ hay đạt PDR superiority. Critic loss hiện vẫn cao (~3×10⁴) dù finite; phải chuẩn hóa reward/long-run kiểm chứng trước khi so sánh khoa học.

## Test & reproduction

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v342_joint_hybrid_matd3.py
/home/aduy/miniconda3/bin/python scripts/gpu/train_joint_hybrid_v342.py \
 --envs 16 --steps 18 --seed 44 --batch-size 32 --learning-starts 3 \
 --updates-per-step 1 --epsilon 0.4 --output /tmp/v342_joint_seed44_e16s18.json
```

- 6/6 V342 tests PASS, gồm mask self/unknown, legitimate categorical exploration, masked replay reject, actor/critic 6× twin Q, **positive nonzero gradient trên output rows continuous và categorical** của tất cả 6 actors, real network GCS/peer/HELLO.
- V342 + V341→V336 + DSDV source historical tests: **117 PASS, 6 CUDA SKIP**; 100x solo train audit diff/unit/smoke **PASS — self-review**.
- CUDA parity **chưa chạy** (host không có NVIDIA driver). **Full20K episodes chưa chạy** và không có checkpoint. Không tự thuê GPU.

## Còn phải làm

1. P_DATA học per-frame và ảnh hưởng SINR desired/interference/CCA, battery correction, retries; ACK chuẩn fixed.
2. Model RX, IDLE, CCA năng lượng có thông số thiết bị rõ, không coi mô hình TX đã là energy hardware validated.
3. Full training env1024 ×20K episodes×1000 horizon, replay500K, batch2048, U4; CUDA parity, nhiều topology và seeds, reward sensitivity, tanh distribution, ablations đầy đủ so V336/V337/V338.
4. 100% SimPy UavNetSim parity **chưa chứng minh**; HELLO110/DS data/hybrid controller là extensions có chủ đích.
