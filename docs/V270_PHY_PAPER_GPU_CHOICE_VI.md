# V270 — Chọn PHY trước training: bằng chứng paper Q1 và GPU paired ablation

**Ngày:** 2026-12-05. **Nhánh:** `experiment/v270-phy-paper-paired-ablation-20261205`. Dựa trên V269/V268, không thay simulator, không sửa YAML chính V267, không bắt đầu MATD3/MASAC training. Đây là *so sánh giả thuyết propagation* và thí nghiệm khả thi dùng oracle biết ground truth, không phải benchmark learner hoặc hiệu chuẩn RF ngoài thực địa.

## I. Blackout: ý nghĩa và semantics

Blackout node-based/communication-denied zones (7 hình tròn bán kính100–140m): nếu vị trí bất kỳ endpoint TX/RX ở trong zone, channel gain=0. Nếu hai endpoints ở ngoài zone, một đoạn thẳng nối chúng xuyên qua đĩa không làm gain=0 **chỉ vì đi xuyên qua blackout**. Trái lại, building 110m là khối vật lý cho safety và suy hao radio LoS/NLoS. Blackout không phải jammer/absorption screen; nếu muốn jammer vật lý cần vị trí/công suất jammer, gain đến máy thu, SINR và kênh làm thử nghiệm riêng. Trong zone, UAV vẫn bay, sense, lưu DS và mang ra ngoài gửi lại. Nên giữ trong SAR để nghiên cứu intermittent delivery/store-and-forward, nhãn rõ `spatially defined communication outage`; không tự gọi là RF jamming.

`tests/test_v269_phy_ds_blackout_pretrain.py`: endpoint-outage & crossing-ray checks trên Warp CPU+CUDA đã PASS. Với source static raw DS: `sum` qua 6 origin sau khi max generation của bản sao cùng nguồn tại receiver. GCS chỉ confirm khi mT>=0.9 và mU<=0.2; chưa thấy lỗi duplicate relay trong các thử nghiệm V269. Không chuyển sang `zhang_max` global vì mất bằng chứng độc lập. **Điều kiện thống kê của DS** (tính độc lập theo thời gian của ảnh chụp liên tiếp cùng góc) vẫn là giả định, không được giải bằng test packet dedup.

## II. Paper/tiêu chuẩn thực sự nói gì

1. **Briso-Rodríguez et al., *IEEE Transactions on Vehicular Technology* 69(3), 2020**, DOI https://doi.org/10.1109/TVT.2020.2968136 : đo ở 1, 4, 12, 24GHz với UAV thấp; trong NLoS, **dưới 4GHz nhiễu xạ là cơ chế quan trọng**, tần số cao hơn multi-path chi phối. Tạp chí Q1 theo SCImago 2025 https://www.scimagojr.com/journalsearch.php?q=17393&tip=sid. **Phạm vi đo là suburban, không xác nhận thông số 20 building cao110m ở 2.4GHz**.
2. **Ni et al., *IEEE Transactions on Intelligent Transportation Systems* 25(11), 2024**, DOI https://doi.org/10.1109/TITS.2024.3418952 : mô hình UWB tính building distribution, path loss, shadow fading và airframe shadowing, đối chiếu ray tracing và phép đo. Q1 SCImago 2025 https://www.scimagojr.com/journalsearch.php?q=18378&tip=sid. Không nên áp trực tiếp thông số UWB vào 802.11b 22MHz.
3. **Hua et al., *IEEE Transactions on Wireless Communications* 24(5), 2025**, DOI https://doi.org/10.1109/TWC.2025.3537766 : UWB time-varying 3D/fading, đo so sánh. Q1 SCImago 2025 https://www.scimagojr.com/journalsearch.php?q=18933&tip=sid ; tính đúng physics hơn đơn biến nhưng không tương ứng trực tiếp 2.4GHz 22MHz fixed-alt SAR.
4. **Safwat et al., *IET Communications* 14, 2020**, DOI https://doi.org/10.1049/iet-com.2019.0964 : mô hình urban A2G thấp có ray tracing + knife edge, tần số 1/2/5.8GHz. Gần geometry nhưng không phải implementation của simulator này; **không gắn Q1 nếu chưa kiểm tra quartile của năm tương ứng**.
5. **ITU-R P.526-16, November 2025**, https://www.itu.int/rec/R-REC-P.526-16-202511-I/en : cơ sở công thức single-knife-edge. **Không phải journal Q1 / conference CORE A***.
6. **Zhou et al., UavNetSim-v1, IEEE/CIC ICCC 2025**, https://arxiv.org/abs/2507.09852 ; source hiện tại https://github.com/Zihao-Felix-Zhou/UavNetSim . Bản paper gốc toàn văn HTML https://arxiv.org/html/2507.09852 Section III nhấn mạnh packet PDR, E2E delay, throughput, routing, MAC và 3D mobility; thí nghiệm Table I 600×600×100m, 15 UAV, không mô tả Sionna hiện đại. Code `master` đã có Sionna Ray Tracing online (`CHANNEL_MODE="online"`, reflection true, diffraction false), hỗ trợ `a2a` với LoS d^-2 và urban NLoS d^-3 × 10^-12/10. **Không nhầm analytic `a2a` là cấu hình Sionna `online` mặc định**, và **không tuyên bố ICCC là CORE A*** khi chưa xác minh.
7. Sionna RT official https://nvlabs.github.io/sionna/rt/api/paths_solvers.html : hỗ trợ reflection/refraction/diffraction có thể bật/tắt riêng. Một kết quả ``Sionna diffraction=false`` **không đồng nghĩa** NLoS loss=0; phản xạ có thể đưa tín hiệu đến máy thu.

### So sánh ý nghĩa mô hình

- **`binary_nlos`**: có/không bị vật cản chắn LoS; khi NLoS dùng d^-3 và excess loss12dB. Cùng nhánh giải tích `UavNetSim phy/a2a.py urban`, không phải online Sionna; ưu điểm dễ tái lập; nhược điểm một tòa nhà thấp hoặc một dãy 20 mái chắn khác nhau có thể bị đơn giản hóa nhiều.
- **`multi_obstacle`**: Friis d^-2 nhân (10^{-12N_{block}/10}), không phải công thức urban d^-3+12dB ở trên; đây là ablation riêng. 12dB/building chưa hiệu chuẩn, có nguy cơ làm các NLoS ít khắt khe hơn. Trong `rooftop_knife_edge`, scalar `rf_per_building_loss_db=12` **không được dùng**.
- **`rooftop_knife_edge`**: Friis d^-2 nhân (10^{-J(v_{dominant})/10}); `max` loss trên roof entry/exit và trên các building. Dựa kỹ thuật knife-edge, nhưng **không phải lời giải multiple-edge chuẩn và không tính reflection/multipath đầy đủ**. Trường hợp tường rất cao (UAV50m, building110m) có thể NLoS nặng. Model này phù hợp kiểm tra tính khó dưới mái, nhưng chưa thể gọi "đã hiệu chuẩn thực địa".
- **Ray tracing Sionna**: hợp lý làm đối chứng *ngoài luồng huấn luyện* tại một tập nhỏ các link/scene với vật liệu antenna hợp lý. Thay toàn bộ Warp PHY thành online RT trong E1024×24000 vector-step sẽ thay đổi chi phí rất lớn; không làm trong bản freeze trước-training.

## III. Kiểm tra trên RTX3060, thực thi đúng Warp V267

- **Cố định:** area1000²m, 6 UAV alt50m, 20 roofs110m, 40 targets, 7 blackouts, Pd/Pf0.9/0.1, noise4.3896e-13W, TX0.1W, threshold6dB; không đổi safety/mask/DS/network. Hai seed44,45; mỗi seed16 worlds = **32 maps/profile**. Tất cả hash map/target/spawn/blackout trước rollout trùng khớp giữa 3 cấu hình cho từng seed (đã in `SEED44_MAP_SHA` và `SEED45_MAP_SHA` trên Vast).
- **Oracle A***: controller biết target truth, chọn 6 tuyến, 10 ticks dwell mỗi vantage, action GCS phát qua Warp MAC/PHY, tốc độ mong muốn7m/s; **KHÔNG phải agent đã học**. Hai chính sách cố định: `no_return` 1200 ticks và `return_home` 600 ticks. Trên seed45 chỉ **638/640 targets được planner phân waypoint**, seed44 là640/640, do giới hạn heuristic; số lấy mẫu thực tế vẫn gần đủ nhờ overlap camera. Kết quả GCS qua DS là end-to-end, không phải PDR.

| Chế độ | PHY | Local camera sampled /40 | GCS confirmed /40 | Maps đạt GCS40/40 |
|---|---|---:|---:|---:|
| Khảo sát rồi đứng yên, 1200s | binary_nlos | 39.906 | **24.969** | **0/32** |
| Khảo sát rồi đứng yên, 1200s | multi_obstacle | 39.906 | **33.969** | **5/32** |
| Khảo sát rồi đứng yên, 1200s | rooftop_knife_edge | 39.906 | **24.969** | **0/32** |
| Thêm quay về vùng GCS, 600s | binary_nlos | 39.906 | **39.906** | **29/32** |
| Thêm quay về vùng GCS, 600s | multi_obstacle | 39.906 | **39.906** | **29/32** |
| Thêm quay về vùng GCS, 600s | rooftop_knife_edge | 39.906 | **39.906** | **29/32** |

**Đối chứng cùng thời điểm tick600 (fair same-time check)**: ở các run `no_return` 1200s, mean GCS ngay tick600 đã bằng giá trị cuối tick1200 (24.969 / 33.969 / 24.969); ở `return_home` tick600 đạt 39.906 cho cả ba. Như vậy khác biệt trong bảng không do việc return chạy ít tick hơn; một phần cặp radio đã plateau từ tick600.

Cả 12 runs hoàn tất exit0; các snapshots in ra `failed=geometry=overflow=0`, không có training. **Hai models binary và roof có cùng trung bình delivery trong hai seed không có nghĩa cùng channel gain**.

### Link snapshot trên 1,024 random worlds (512/seed, vị trí UAV giống nhau qua mode)

`v270_link_snapshot.py`: lấy mẫu UAV XY hợp lệ ngoài building (+5m) và cách nhau ít nhất52m, giữ GCS thật; tính ideal single-transmitter SNR, không gồm collision/CCA/retry/interference. Cả 3 mô hình có cùng số không thể kết nối tại endpoint vì blackout.

| Metric (tổng cả hai seed) | binary_nlos | multi_obstacle | rooftop |
|---|---:|---:|---:|
| A2A zero gain (endpoint blackout) | 52.58% | 52.58% | 52.58% |
| A2A ideal SNR≥6dB (all pairs) | 9.90% | 20.22% | 9.89% |
| UAV–GCS zero gain | 30.91% | 30.91% | 30.91% |
| UAV–GCS ideal SNR≥6dB (all pairs) | 22.18% | 26.82% | 22.18% |

**Không** đặt `pdr=22.18%` hay `gcs_success=22.18%`: đây chỉ là xác suất SNR lý tưởng trên tập cặp vị trí ngẫu nhiên. Kết quả MAC end-to-end còn phụ thuộc routing, backoff, blackout, queue, energy và trajectory. Trên RTX3060 cho E1024, microbenchmark 30 lần `_update_phy` sau 5 warmup cho các mode đều có median **~0.12ms/call** ở scene khởi tạo; chỉ là PHY-kernel timing, không suy ra learner training time.

## IV. Khuyến nghị chốt nghiên cứu

**Giữ `rooftop_knife_edge` làm primary *geometry-aware, diffraction-based benchmark assumption* cho V267/V269.** Lý do: bài toán của người dùng là UAV h50m bay quanh 20 roofs h110m; Q1 IEEE TVT 2020 có bằng chứng nhiễu xạ quan trọng cho low-alt NLoS dưới4GHz; rooftop đưa vị trí/chiều cao building trực tiếp vào loss. Đây là lựa chọn hợp lý để so sánh MATD3/MASAC trên cùng MDP **chứ không phải chứng minh nó là model thực địa chính xác nhất**.

**Thêm `binary_nlos` thành sensitivity / robustness ablation** vì nó khớp mô hình phân tích `urban` của UAVNetSim khi selected `a2a`, và là một baseline dễ tái lập. **`multi_obstacle` làm optimistic/weaker NLoS ablation** chứ không chọn vì GCS giao được nhiều hơn. `rooftop` và `binary` mang mô hình khác nhau nhưng trial seed44/45 cho GCS delivery bằng nhau ở oracle, nên vẫn cần link-level PDR & more seeds nếu dùng để công bố.

Nếu reviewer hỏi "vì sao không Sionna online": nói rõ chưa có realistic urban material/antenna calibration và chi phí 1024×24k rollout; có thể dùng offline RT validation trên subset of map/link. Nếu muốn phản ánh reflection nghiêm túc, cần thiết kế profile cải tiến có validation, không âm thầm sửa mái110m hoặc noise/SNR threshold để tăng reward.

**Quyết định đã thực thi:** chỉ thêm code audit/test/document. V267 production scenario vẫn `rf_obstacle_model: rooftop_knife_edge`; DS `sum` và blackout node-based giữ nguyên; không training, không push GitHub. Không hứa đã kiểm tra Kaggle T4×2.

## V. Tái lập và bằng chứng

```bash
# 1) Ideal link-gain paired GPU snapshot (2 seeds ×512 worlds)
PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v270_link_snapshot.py --device cuda:0 --envs 512 --seeds 44 45 --output outputs/v270_phy_choice/gpu_snapshots_env512_s44_s45.json

# 2) Chuẩn bị 3 profile YAML từ bản gốc V267, CHỈ thay rf_obstacle_model
python - <<'PY'
import yaml
from pathlib import Path
root=Path('research/zhang_xue/configs/scenario_v267_energy220k_h1200_h50_a45_b20_t40_rooftop.yaml')
out=Path('outputs/v270_phy_choice');out.mkdir(parents=True,exist_ok=True)
c=yaml.safe_load(root.read_text())
for model in ('binary_nlos','multi_obstacle','rooftop_knife_edge'):
  d=dict(c,rf_obstacle_model=model)
  (out/f'scenario_{model}.yaml').write_text(yaml.safe_dump(d,sort_keys=False))
PY

# 3) Hai seed, 3 PHY, oracle không quay về và có quay về
for seed in 44 45; do
  for model in binary_nlos multi_obstacle rooftop_knife_edge; do
    profile="outputs/v270_phy_choice/scenario_${model}.yaml"
    PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v268_oracle_route_gpu.py --config "$profile" --envs 16 --seed "$seed" --steps 1200 --device cuda:0 --speed 7 --output "outputs/v270_phy_choice/${model}_no_return_s${seed}_16x1200.json"
    PYTHONPATH=.:src:research/zhang_xue/src python scripts/audits/v268_oracle_route_gpu.py --config "$profile" --envs 16 --seed "$seed" --steps 600 --device cuda:0 --speed 7 --return-home --output "outputs/v270_phy_choice/${model}_return_home_s${seed}_16x600.json"
  done
done

# 4) Bắt buộc xác thực có đủ 12 JSON, metadata và paired plans
python scripts/audits/v270_phy_ablation_summary.py --results-dir outputs/v270_phy_choice --out-json outputs/v270_phy_choice/aggregate_results.json
```

Tệp raw JSON + logs (`outputs/v270_phy_choice/`) lưu trên Sandbox nhưng **không commit** vì governance loại bỏ raw artifacts khỏi Git. Test `tests/test_v270_phy_ablation_summary.py` kiểm tra metadata, đủ run, fail flag, matching orphan/plan across PHY và chống nhận nhầm kết quả.
