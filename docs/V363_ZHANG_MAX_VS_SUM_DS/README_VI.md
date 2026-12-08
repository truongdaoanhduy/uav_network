# V363 — So sánh đúng Zhang MAX (Eq.16) với SUM theo provenance của V362

**Mục tiêu:** Trả lời liệu có nên đổi DS của flow V362 sang đúng `MAX` trong Zhang, và liệu `SUM` đã chống trùng packet trong V362 có đáng giữ không. Chỉ thử nghiệm, **không đổi cấu hình sản xuất, không huấn luyện MAX**.

## 1. Paper gốc và đường chạy thực sự

**Nguồn Zhang:** Boquan Zhang et al. (2024), *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE Transactions on Intelligent Vehicles, 9(2), DOI `10.1109/TIV.2024.3352581`. Trang **3831**: Eq.(14) và (15) tăng số đếm lần phát hiện dương/âm bằng cảm biến; **Eq.(16) lấy MAX riêng trên hai số đếm qua các UAV**, không phải MAX xác suất `m(F)`; Eq.(17) tính DS mass. Trang **3833**: Eq.(27) thưởng giảm m(U), Eq.(28) thưởng m(F) cắt lên threshold.

**SUM V362 hiện tại:**

- `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py::_fuse_uq88_v79`: cộng các `ledger_pos/neg` của **origin riêng** trong ledger của từng receiver, bỏ các bản ghi `generation<0`.
- `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py::_compute_zhang_reward_v288`: SUM đúng số đếm **tự origin** `net.ledger_[pos/neg][env,u,u,cell]` của 6 UAV; sau đó tính Eq27/28.
- `scripts/gpu/train_joint_radio_v345.py`: Actor quan sát private DS (đường SUM) + reward team Eq27/28 + thông tin GCS mới để thưởng giao DATA; **không thưởng packet duplicate** từ V362.

**Phân biệt:** Nếu chuyển MAX trong mô hình thực, cần xem lại ít nhất hai đường DS ở trên và cân nhắc observation, target confirmation và reward đồng nhất. Chỉ thay MAX ở GCS nhưng không đổi team reward/observation tạo **hai định nghĩa belief khác nhau**.

## 2. Cách so sánh — dựa trên cùng dữ liệu thật

Tạo **một world thật V362** với reset, sensor Pd=.9/Pf=.1, building/blackout, PHY/MAC DSDV, HELLO/DATA, nhận GCS. Chạy Actor Hybrid MATD3 **chưa train, epsilon=1.0** để lấy cùng trajectory và sinh các bản ghi quan sát **thật của simulator**. Sau mỗi timestep đọc:

- **TEAM:** 6 ledger tự-origin `(u,u,cell)` của 6 UAV, giống đầu vào reward `mission_v288.py` hiện tại.
- **GCS:** ledger `(gcs,origin,cell)` **chỉ từ packet đã được thực sự giải mã/nhận**; bản sao đến từ relay khác vẫn chung origin.

Với cùng positive/negative counts của 6 nguồn cho mỗi ô:

```
Zhang MAX: N+ = max_u(N_u+),  N- = max_u(N_u-)
V362 SUM:  N+ = sum_u(N_u+),  N- = sum_u(N_u-)
```

Cả hai dùng **hàm `_ds_v79` Warp gốc của V362** để tính `(mF,mE,mU)`, không dùng công thức xấp xỉ khác. `SUM` được kiểm tra parity trực tiếp với bonus Eq27/28 do world thực vừa tính tại mỗi bước. `MAX` chỉ là **counterfactual hậu nghiệm** trên cùng dữ liệu; Actor không được chạy lại/huấn luyện bằng MAX.

Tính cognitive bonus 30×delta ignorance, discovery 10×mF crossing 0.95 (chỉ đúng ý nghĩa đối với TEAM; ở GCS đó là diagnostic giả định nếu áp dụng công thức này cho belief của GCS). Sử dụng `truth` **chỉ để đánh giá false/true confirmation offline**, không đưa ground truth cho Actor. Tổng `ô–bước` đếm một ô một lần ở mỗi timestep; không phải số target độc nhất.

## 3. Các ví dụ cụ thể từ Warp thực (mf=me=0.8, threshold=0.95)

| Quan sát nguồn | MAX: mF / mU | SUM: mF / mU | Hệ quả |
|---|---|---|---|
| UAV0 nhận 1 dương, UAV1 nhận 1 dương, độc lập | .80 / .20 | **.96 / .04** | SUM xác nhận, MAX chưa |
| UAV0 nhận 2 dương, UAV1 nhận 2 dương | .96 / .04 | **.9984 / .0016** | SUM tự tin hơn |
| Chỉ UAV0 nhận 2 dương | .96 / .04 | .96 / .04 | Hai phương pháp bằng nhau |
| UAV0 1 dương, UAV1 1 âm | .444444 / .111111 | .444444 / .111111 | Cùng tổng khi không trùng loại evidence |
| Không có quan sát | 0 / 1 | 0 / 1 | Giữ ignorance 100% |

Nếu 2 dương là **hai báo động giả có tương quan**, SUM có thể xác nhận một ô trống ngay sau 2 UAV báo dương. Nhưng nếu đó là hai phép đo **độc lập và đúng**, SUM cũng tận dụng thông tin độc lập nhanh hơn MAX. **MAX không phải chứng minh độ chính xác hay tính độc lập cao hơn**, chỉ là phép hợp nhất bảo thủ.

## 4. Thử nghiệm thật: 128 môi trường × 30 bước × 2 seed (43 và 44)

Nguồn máy: `fixed_trace_128env_30step_seeds43_44.json` — V362 CPU, **không train**, các lượt hành động/model cùng nhau cho cả 2 cách so sánh. Tổng **256 world, 7.680 world-step**; mạng thực đã nhận **6.340 DATA packets** tại GCS, không có MAC overflow trong thử nghiệm.

### TEAM belief (đầu vào Eq27/28 của V362)

| Chỉ số cộng hai seed | Zhang MAX | V362 SUM |
|---|---:|---:|
| Lượt **ô–bước** xác nhận đúng target (`mF≥.95`) | **3.088** | **3.104** |
| Lượt **ô–bước** xác nhận nhầm ô trống | **88** | **111** |
| Target thật xác nhận **tại bước 30** (tổng 256 world) | **254** | **254** |
| Ô trống xác nhận nhầm **tại bước 30** | **6** | **6** |
| Tổng hypothetical Zhang Eq28 bonus (10/crossing) | **3.470** | **3.650** |
| Tổng Zhang Eq27 cognitive bonus (30×delta mU) | **297.670,90** | **297.707,21** |

- Seed43: MAX/SUM ô–bước **đúng** 1.420/1.429; **nhầm** 31/44; Eq28 1.720/1.800.
- Seed44: MAX/SUM ô–bước **đúng** 1.668/1.675; **nhầm** 57/67; Eq28 1.750/1.850.

**SUM tạo 23 ô–bước xác nhận sai nhiều hơn** trong 256 world, so với 88 của MAX (+26,1%); số ô–bước đúng tăng 16 (+0,52%). Nhưng ở bước 30, số target thật được xác nhận **bằng nhau** (254), cùng số false positives cuối (6). Đó là một phép đo ngắn với actor chưa train, **không phải bằng chứng rằng MAX sẽ có final precision tốt hơn sau huấn luyện**.

### GCS belief (chỉ các bằng chứng đã qua mạng thật)

| Chỉ số cộng hai seed | Zhang MAX | V362 SUM |
|---|---:|---:|
| Lượt ô–bước xác nhận đúng | **2.238** | **2.247** |
| Lượt ô–bước xác nhận nhầm | **72** | **92** |
| Target đúng được xác nhận tại bước 30 | **197** | **197** |
| Ô trống nhầm tại bước 30 | **6** | **6** |
| Giả sử dùng Eq28 tại GCS: total crossing bonus | **2.250** | **2.340** |

V362 thực tế thưởng Eq27/28 **trên TEAM**, **không phải** GCS; các cột Eq27/28 ở GCS là **chỉ số counterfactual để đối chiếu**, không phải reward thật đã nhận. DS của GCS không hề thay đổi trong lần audit này.

### Pilot 64 env × 12 bước × 2 seed

Lưu `fixed_trace_64env_12step_seeds43_44.json`. Kết quả tương tự: MAX/SUM TEAM false cell-steps seed43 là **2/9**, seed44 là **7/15**; số true cell-steps lần lượt **70/72** và **148/150**. Điều này chỉ kiểm chứng xu hướng trên một số bước đầu, không tạo thêm kết luận về hội tụ.

## 5. MAX/SUM có ngăn spam DATA không?

**Không nên dùng MAX như một giải pháp thay thế chống trùng.** Điều chỉnh fusion toán học không sửa được một reward cộng trực tiếp theo packet, và không bảo đảm giao thức có ACK/dedup. V362 đã giải quyết bằng `origin/cell/generation` và bộ đếm DS entry mới tại GCS. Trong test Warp receiver thực V363:

- UAV0 gửi `(origin0,cell1,gen5,pos2)` tới GCS qua TX UAV0, packet seq11.
- Cùng dữ liệu đó đi qua TX UAV1, packet seq12.
- `stats_gcs` tăng từ 1 lên 2 (2 packet); `gcs_novel_evidence_v362` vẫn **1**; **cả hai bản đồ MAX và SUM không đổi**.

## 6. Kết luận và lựa chọn trước huấn luyện

- Muốn **tái hiện Eq.(16) của Zhang đúng nhất**: dùng MAX riêng hai count trên 6 origin. Chấp nhận ít khai thác quan sát độc lập hơn; cần đổi nhất quán TEAM/observation/GCS nếu áp dụng thực vào V362.
- Muốn tận dụng **các quan sát độc lập từ nhiều UAV**: SUM **chỉ trên origin duy nhất**, như V362, là hướng hợp lý; cần kiểm soát tương quan, cảm biến false positives và calibration DS, không kết luận mọi phép đo độc lập.
- Trong thử nghiệm này, MAX bảo thủ hơn với **ít false-confidence cell-steps**, nhưng hai phương pháp có **cùng số target xác nhận cuối** sau 30 bước. Chưa đủ căn cứ chọn cố định thuật toán tốt nhất.
- **Giữ V362 sản xuất chưa đổi**, bảo lưu hai chế độ trong audit V363. Nếu muốn so sánh chính thức, cần hai lần **full end-to-end training** MAX vs SUM với cùng seeds/topology và reward cho từng phương pháp, rồi đo target precision/recall, time-to-confirm, AoI, năng lượng, PDR, false confirmations và learning stability.

## 7. Kiểm chứng, phạm vi và giới hạn

- Test `tests/test_v363_zhang_max_sum_audit.py`: số học Warp vs công thức DS độc lập; MAX/SUM một nguồn, nhiều nguồn, xung đột; không lặp bản ghi; test packet qua relay mới dùng RX kernel gốc; real world parity với reward V362.
- `tests/test_v362_gcs_novelty_antispam.py`: hồi quy chống spam.
- `verify_gate_locks_v349.py` và `verify_fullflow_attestations_v353.py`: G01–G11 đã được khóa từ V362 vẫn VALID. **Không reopen gates** vì V363 chỉ tạo mới scripts/audit, tests, docs; không sửa source flow.
- **Không đo CPU↔CUDA**, không train policy dưới MAX, không đánh giá 20.000 episodes, không thử nhiều seed để kết luận thống kê.

### Tái hiện

```bash
export PYTHONPATH=research/zhang_xue/src:.
/home/aduy/miniconda3/bin/python scripts/audit/compare_zhang_max_sum_v363.py --envs 128 --steps 30 --seeds 43 44 --output /tmp/zhang_max_sum_128env.json
/home/aduy/miniconda3/bin/python -m pytest -q tests/test_v363_zhang_max_sum_audit.py tests/test_v362_gcs_novelty_antispam.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_gate_locks_v349.py
/home/aduy/miniconda3/bin/python scripts/audit/verify_fullflow_attestations_v353.py
```
