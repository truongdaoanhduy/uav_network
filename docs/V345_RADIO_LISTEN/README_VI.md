# V345 — Radio energy RX/IDLE listening + 5-action hybrid MATD3 joint pipeline

**Nhánh:** `experiment/v345-radio-listening-energy-20261208` từ V344. Các phiên bản baseline V336→V344 được giữ nguyên.

## Mô hình và giới hạn khoa học

Mô hình **tham số hóa theo thiết bị** (bắt buộc cung cấp `P_IDLE >= 0`, `P_RX >= P_IDLE`, không mặc định bằng thông số một loại radio giả tưởng):

```text
T_LISTEN = max(0, dt_s - min(dt_s, actual_MAC_TX_airtime))
T_RX_DECODED = min(T_LISTEN, measured_PHY_successful_RX_airtime)
E_IDLE+RX = P_IDLE*T_LISTEN + (P_RX - P_IDLE)*T_RX_DECODED
E_TOTAL_RADIO = E_TX_DC + E_IDLE+RX
E_TX_DC = T_ALL_TX * (0.5+0.1/0.2) + ΔE_HELLO + ΔE_DATA
```

**Không double-count TX và listening:** `T_LISTEN=dt−T_TX`, còn RX thêm chênh `P_RX−P_IDLE` lên thời gian decode được. CSMA CCA và nghe gói không giải mã được tính ở mức `P_IDLE` (cận thấp nếu `P_RX>P_IDLE`); packet đã giải mã HELLO, DATA, MAC/network ACK tính thời lượng RX thật từ PHY kernel. **Đây chưa phải radio state-trace đầy đủ**: lost preambles, corrupted RX, sleep, per-hardware PA efficiency chưa mô hình hóa; dự án không có datasheet radio cụ thể. Khoản `P_IDLE` còn tính cho radio awake cả một bước (không dự đoán thời điểm pin cạn giữa bước), `Kahan` dùng để bù sai số pin nhỏ. Với TX, V337/V343 đã giữ power snapshot per-frame và energy theo airtime, ACK luôn fixed100mW.

- `state_v67.py`, `layout_v67.py`, `runtime_v67.py`, `reset_v67.py`: thêm opt-in `radio_listen_energy`, `rx_decoded_airtime_us`, `radio_listen_energy_j` mặc định OFF.
- `events_v67.py`: RX decoded airtime chỉ cộng khi MAC/PHY thành công, ở receiver-local radio (gồm HELLO và network PHY ACK). Không dùng neighbor oracle.
- `radio_listen_v345.py`: tích hợp idle power và decoded RX delta rồi ghi Kahan vào battery; không ảnh hưởng base behavior khi flag OFF.
- `mission_v80.py`: cờ `radio_listen_energy_v345`, `radio_idle_power_w_v345`, `radio_rx_power_w_v345` và tính trước retirement; yêu cầu CPU V343 enabled.
- `scripts/gpu/radio_listen_world_v345.py`: World opt-in; `scripts/gpu/train_joint_radio_v345.py` dùng đúng **V344 hybrid actor** (XY2+P_HELLO+P_DATA+recipient8), reward tính radio total TX+RX/IDLE. CLI bắt buộc cấp rõ công suất, tránh nhầm tham số minh họa với đo thực nghiệm.

**Cơ sở:** các bài khảo sát radio mode và listening cho WSN, gồm [Energy-Efficient Sensing in Wireless Sensor Networks Using Compressed Sensing](https://pmc.ncbi.nlm.nih.gov/articles/PMC3958246/) (radio idle/listening gần RX ở nhiều thiết bị) và [Wireless Sensor Network Energy Model and Its Use in the Optimization of Routing Protocols](https://www.mdpi.com/1996-1073/13/3/728) (các trạng thái RX/CSMA/TX). Các bài trên không mặc định chứng minh hai con số W minh họa dưới đây đúng với radio UAV.

## CPU pilot 3 seeds, 16 env × 18 steps, 15 policy updates/seed

Tham số **ví dụ kiểm thử không đo thực nghiệm**: `P_IDLE=0.20W`, `P_RX=0.25W`.

| seed | GCS DATA | Peer DATA | mean P_HELLO | mean P_DATA | RX+IDLE joules UAV | all radio joules UAV |
|---:|---:|---:|---:|---:|---:|---:|
|43|238|1.136|285,13 mW|273,73 mW|345,346|352,451|
|44|217|1.215|258,93 mW|258,97 mW|345,315|352,294|
|45|139|1.222|265,36 mW|261,46 mW|345,332|352,305|

Tất cả **0 MAC overflow**, 15 hybrid TD3 updates/seed; không khẳng định hiệu quả chính sách hội tụ/trội baseline. Vì 0.20 W idle cho 6 UAV×16 environments×18s ≈ 345.6 joules nên đây là phần lớn điện năng radio; công suất giả định phải thay bằng thiết bị thực trước công bố.

## 1.024 environments × 5 steps CPU smoke

- HELLO frame generated: **86.016**.
- GCS DATA offered/received: **24.576 / 24.576**.
- Retries: **4.780**; MAC overflow: **0**.
- RX decoded airtime last tick: **35.490.040 µs** cộng tất cả UAV.
- RX+IDLE joules last tick: **1.228,553 J** cộng tất cả UAV/môi trường.

Đây chỉ là kiểm tra runtime CPU quy mô 1024 và topology đơn giản, PDR này không phải hiệu năng đa topology khi tập dài.

## Tests & chạy lại

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python -m pytest -q \
 tests/test_v345_radio_listening_energy.py tests/test_v345_joint_radio_energy.py
/home/aduy/miniconda3/bin/python scripts/gpu/train_joint_radio_v345.py \
 --envs 16 --steps 18 --seed 44 --batch-size 32 --learning-starts 3 \
 --updates-per-step 1 --epsilon .4 \
 --radio-idle-power-w .2 --radio-rx-power-w .25 \
 --output /tmp/v345_joint_seed44_e16s18.json
```

**137 PASS, 6 CUDA SKIP** trên bộ V345→V336+UavNetSim/DSDV; 100x solo critical network self-review diff+unit+property **PASS**. Máy không có driver CUDA; không chạy CUDA parity hay 20K training. Chưa thể xác nhận bit-level equivalence tất cả UavNetSim SimPy traces, vì HELLO110, hybrid MATD3, DS payload, PHY extensions là những thay đổi có chủ ý.

## Lộ trình xác minh còn phải làm

- Chọn module 802.11b/UAV radio thực và hiệu chuẩn P_TX circuit, PA efficiency vs power, P_RX/P_IDLE/CCA, PHY collision/error receive airtime, sleep và nhiệt; mô hình này chỉ là lower-bound RX estimate khi có failed receptions.
- CUDA regression/parity 1024 env, full flow 20.000 episodes ×1.000 steps ×U4 updates, batch2048, replay500K (hoặc tương đương trên GPU), multi-seed, multi-topology, PDR matured, energy/per-target AoI, reward stability và ablation V336→V345. Không tự thuê GPU.
