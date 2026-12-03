# V242 — ĐÁNH GIÁ BẰNG CHỨNG 26 NHẬN ĐỊNH, KIỂM TOÁN PAPER Q1 VÀ SỬA MÃ CÓ TEST THẬT

**Báo cáo tiếng Việt; ngày 04-12-2026.** Branch `experiment/v242-evidence-driven-qa-fixes-20261204` từ frozen V241 (`4d74e318e678b2e93f2b77311091312efbeef887`). Không cập nhật V241 hoặc main. Source ZIP toàn bộ chứa 100% repo đã commit cùng dữ liệu, test và hình thực từ Warp reset.

## Tiêu chuẩn chấp nhận thay đổi

1. **Bug thật:** phải có đường đi code, test chứng minh contract sai, fix nhỏ và test regression CPU/CUDA. Chỉ gọi FIXED khi chạy được.
2. **Mismatched CPU–GPU:** một khác biệt không tự động là bug. Giữ baseline cũ khi thay đổi hành vi đồng thời mà chưa kiểm soát mô hình và parity.
3. **Thông số học thuật:** chỉ gọi `paper-supported` khi nguồn gốc hỗ trợ đúng **công thức** hoặc **nguyên lý**, không biến tham số tự đặt thành tiêu chuẩn IEEE/ITU. Q1 (quartile tạp chí) và A* (xếp hạng hội nghị) là hai hệ khác nhau.
4. **Cải thiện hiệu suất ML:** 1 seed / 1000 bước/8 world chỉ kiểm tra pipeline, không kết luận hội tụ hay tăng hiệu suất. Mỗi thay đổi reward, dynamics, observation, battery, geometry là một ablation **MDP khác**.

## Kết quả thực nghiệm tái kiểm chứng

### A. Sau khi sửa MAC / RNG / geometry, train trên Vast RTX 3060 Ti

| Chỉ số | MATD3 V242 | MASAC V242 |
|---|---:|---:|
| World vectorized | 8 | 8 |
| Vector-steps | 1000 | 1000 |
| Transitions | 8000 | 8000 |
| Real learner updates | 993 | 993 |
| Completed episodes | 8 | 8 |
| Safety failures | 0 | 0 |
| Mean episodic return (train) | 8.89 | 331.86 |
| Mean GCS delivery | 38.33% | 35.00% |
| Mean team coverage, 400 cells | 31.53% | 34.66% |
| Mean battery remaining | 18.77% | 27.53% |
| Integration and safety gates | PASS | PASS |

**Nguồn log learner:** MATD3/MASAC được chạy tại commit thử nghiệm `e5b883e7` trước bản self-review bổ sung retry-route; commit cuối `b2fccc0e` được xác minh riêng bởi 22 targeted CUDA tests và full episode scripted 4×1000 bước. Không quảng cáo rằng learner 1000 bước được train lại trên commit cuối.

**Không so sánh các return này với V241**: V242 dùng `e_max_j=220kJ` và khác bản sửa MAC/random geometry, không chỉ thay một biến. Đây không phải bằng chứng MASAC hội tụ, actor tránh bão hòa Tanh hoặc policy hiệu quả dài hạn. `*.progress.jsonl` trong thư mục này là bằng chứng bước chạy của từng thuật toán.

### B. 2560 reset Warp CUDA trên 5 seed

2560 world reset (seed [44, 45, 46, 47, 48], 128 world/seed, init+3 resets). `zero_error_contract=True`; toàn bộ violations bằng **0**: target trùng ô, building overlap, blackout overlap, spawn trái giới hạn, vật cản xâm phạm launch, nhầm radius và thiếu target. Thử nghiệm này chứng minh không phát hiện lỗi trong **mẫu thử**, không phải chứng minh generator luôn thành công mọi seed/world. File `gpu_reset_2560_v242.json`.

### C. Thử pin thực, chứ không chỉ tính trên giấy

Cùng **4 world, seed44, stationary actions**, environment Warp V80 CUDA, cùng RNG/MAC và 15 building +7 blackout +30 targets. Chỉ khác `e_max_j`:

| Giới hạn pin | Bước cuối | Nguyên nhân dừng | Pin trung bình còn (J/UAV) | Kết luận |
|---|---:|---|---:|---|
| 180000 J V241 | 981 | all 6 UAV depleted | 0 | Thiếu thời lượng hover 1000s |
| 220000 J V242 candidate | 1000 | horizon truncated | 36508.58 | Đủ thời lượng hover 1000s trong thử nghiệm |

Công suất từ chính source `uav_step_energy_j(v=0, tx_airtime=0)` = **183.49 W**. Tương ứng 180kJ/183.49=980.98s, 220kJ/183.49=1198.98s. **Kết luận: 220kJ giải được failure hover budget, không chứng minh tốt hơn khi UAV di chuyển hoặc học RL.** File `gpu_energy_rf_ablation_s44_e4.json` và CPU reference tương ứng.

### D. RF sensitivity: không giả vờ là đo đạc thực địa

Công thức `g=G0/max(d,1)^2 × 10^(-K L/10)`, trong test K=2, khoảng cách 300m, cao 50m, hai hộp 3D cắt đoạn. Kết quả tham số hóa NumPy theo cùng PHY kernel (không phải real RF measurement):

| L (dB/mỗi building) | Tổng dB | gain so với không bị chặn |
|---:|---:|---:|
| 0 | 0 | 0.99999998 |
| 6 | 12 | 0.06309573 |
| 12 | 24 | 0.00398107 |
| 20 | 40 | 0.00010000 |

V241/V242 chọn **12 dB mỗi building** là một *surrogate nghiên cứu*, không phải attenuation được hiệu chuẩn theo vật liệu hay chuyển trực tiếp từ ITU P.2109. Bằng chứng kernel actual CPU/CUDA và LOS rooftop nằm ở `tests/test_v241_invariants_and_physics.py` và logs V241 thừa kế.

### E. CUDA full episode sau bản sửa MAC self-review

`gpu_v242_final_sweep_1000_e4.json` kiểm thử **source commit `b2fccc0e`** sau khi sửa thêm HELLO orphan retry: **4 world × 1000 steps**, mọi world kết thúc bằng horizon truncation, **0 failed, 0 network overflow**, số target GCS xác nhận [21,15,20,16] /30. Đây là scripted sweep, không phải trained-policy performance.

### F. Invalid action: đã xác nhận nhưng không đóng bug

Dùng `NaN` trong đầu vào action UAV0: `validate_actions_v93` đặt `failed=1`, `safety_reason=16`, `reward=-100`, **nhưng `network.now` vẫn tăng từ {bug['before_now_us'][0]} lên {bug['after_now_us'][0]} µs**. Đó là một lỗ hổng thứ tự logic trong `mission_v80.py:step()`; quyền sở hữu đồng hồ sự kiện `n.step(1_000_000us)` chưa được mask bởi `failed`.

V242 đặt **pytest xfail(strict=True)** bằng test thật `test_known_invalid_action_must_not_advance_network_clock`, lưu JSON tại `confirmed_invalid_action_network_tick.json`. Không đánh dấu PASS. Giải pháp đúng phải thêm device-side per-world gate xuyên suốt producer/HELLO/MAC/sensing hoặc thiết kế transactional rollback an toàn; kiểm tra lỗi `.numpy()` mỗi lần step trên GPU gây host synchronization và không thích hợp CUDA graph capture. Chưa có patch an toàn được xác minh nên **giữ issue OPEN**, dù smoke training dùng action finite và PASS.

## 2. Nhật ký sửa đổi production: vì sao giữ hoặc loại

**FIXED V242**:
- `events_v67.py`: khi `retries>0`, retransmit đúng `active_slot`; HELLO hoặc E2E ACK mới không trộm retry count/CW. Không khóa lại loại gói sau khi retry hết hạn hoặc queue entry bị xóa; các trường hợp không có route vẫn store-carry-forward. **Test actual Warp radio SoA CPU/CUDA**, không chỉ search text.
- `random_scene_v230.py`: công trình và blackout tránh cross-seed XOR aliasing có cấu trúc bằng 64-bit pair key. V241 UAV spawn đã hash 64bit độc lập, không sửa lại. Pigeonhole: chỉ seed32 sau hash nên không thể bảo đảm không collision trên tất cả đầu vào, nhưng đã phá alias dạng XOR cụ thể.
- `runtime_v67.py`: tagged rectangle `[cx,cy,half-width,-half-length]` hợp lệ; legacy cylinder `[cx,cy,radius,+height]` vẫn hợp lệ. **Chỉ helper legacy**, không phải main V80 kernel.
- `environment/core.py`: CPU fallback spawn dùng distance tới rectangle thay vì nhầm halfwidth là radius của circle. **Chỉ fallback**; standard spawn/quỹ đạo GPU giữ không thay đổi.

**KEEP / DEFER có lý do**: observation phải là private local measurement (không oracle toàn bản đồ), POCS bảo thủ chưa có unsafe evidence, safety CPU bit32 cần chuẩn hóa cùng feasible set, thứ tự packet CPU vs Warp khác policy, random geometry domain cố ý giới hạn, FP penalty once-per-cell là event penalty, AoI latest timestamp là AoI chuẩn, PLCP/CCA thuộc surrogate, no-network là local-outage không phải nhiễu xạ/cản sóng 3D.

**Xung đột thí nghiệm:** V242 mã nguồn fix MAC/RNG dùng trong branch; file `scenario_v241_strict_nonoverlap.yaml` vẫn 180kJ cho tái lập lịch sử trên branch mới, còn `scenario_v242_energy220k_candidate.yaml` là opt-in tăng 220kJ. **Không tăng giảm safe distance 50m, không hạ nhà xuống 30m, không xóa first_visit** vì sẽ làm nhiệm vụ dễ hơn nhưng không chứng minh khắc phục lỗi; các ý tưởng này cần ablation so sánh cùng seed, multiple seeds và held-out eval.

## 3. Bảng phán quyết theo từng claim code + evidence + action

Bảng dưới là bản tra cứu nhanh. Chi tiết **đường dẫn hàm, nguyên do và action** từng claim ở `claims_verdicts.json`, xuất thêm `claims_verdicts.csv`.

| ID | Kết luận | Hành động | Nhận định |
|---|---|---|---|
| `P0-OBS` | `PARTIALLY_CONFIRMED_NOT_PROVEN` | `DEFER` | Observation 549D hoàn toàn thiếu obstacle/blackout nên POMDP không học nổi |
| `P0-SAFETY` | `CONFIRMED_IMPLEMENTATION_MISMATCH` | `DEFER` | GPU bit32 2-step viability chấm terminated nhưng CPU không chạy guard |
| `P0-PENDING` | `CONFIRMED_DEFAULT_POLICY_DIFFERENCE` | `DEFER` | GPU Stop-and-Wait chờ E2E_ACK 10s trong khi CPU gate false; pack 62 cells khác thứ tự |
| `P1-RETRY` | `CONFIRMED_FIXED` | `FIXED` | MAC retransmission thay active_slot đang chờ bằng E2E ACK hoặc HELLO mới |
| `P1-ACTION` | `CONFIRMED_OPEN` | `OPEN` | Action NaN/invalid vẫn làm MAC chạy 1 giây rồi mới trả reward -100 |
| `P1-RNG` | `CONFIRMED_FIXED` | `FIXED` | XOR seed tạo alias cùng building/blackout layout giữa seed/world khác nhau |
| `P1-BUILDING-RETRY` | `CONFIRMED_BOUNDED_SEARCH_RISK` | `DEFER` | GPU 15 buildings chỉ có tối đa 512 proposals mỗi building, thiếu global restart |
| `P1-EDGE` | `PARTIALLY_CONFIRMED` | `DEFER` | Blackout centers [3..16] tạo đường biên sạch sóng 35–75m |
| `P1-FIRSTVISIT` | `CONFIRMED_BY_FORMULA` | `DEFER` | Thưởng first_visit cả ô trong vùng target-exclusion 201m quanh GCS |
| `P1-AOI` | `NOT_A_GENERAL_BUG` | `KEEP` | Dùng gcs_latest khiến delay AoI được reset theo evidence mới hơn |
| `P1-FP` | `CONFIRMED_DESIGN` | `KEEP` | fp_ever chỉ phạt sai báo động một lần dù unlatch trở lại |
| `P2-POCS` | `TRUE_EXPRESSION_UNPROVEN_BUG` | `DEFER` | 0.5*wsum*a_max lúc một UAV chết pin giảm budget khả dụng |
| `P2-ORDER` | `CONFIRMED_ORDER_DEPENDENCE_NOT_DEADLOCK` | `DEFER` | Pass 2 coordinate descent quét i<j nên có ưu tiên thứ tự UAV |
| `P2-CORNER` | `CONFIRMED_CONSERVATIVE_DIFFERENCE` | `KEEP` | AABB nở L-infinity 2m ở góc nhưng L2 braking clearance |
| `P2-PHY-ADAPTER` | `CONFIRMED_FIXED_LEGACY_ONLY` | `FIXED` | normalize_phy_inputs bác building rectangle mã hóa negative-halfY |
| `P2-SPAWN` | `CONFIRMED_FIXED_FALLBACK_ONLY` | `FIXED` | CPU fallback _ensure_safe_spawn dùng br như bán kính tròn |
| `P2-LEGACY` | `NOT_A_CURRENT_V241_BUG` | `KEEP` | Hardcoded N6/1000m và mac_functions.py không tương ứng latest |
| `P2-BUDGET` | `CONFIRMED_FIX_CANDIDATE` | `OPTIONAL_220K` | 180kJ không đủ thời lượng 1000s nếu hover liên tục |
| `P2-RF-12DB` | `REJECTED_AS_STANDARD` | `KEEP_SURROGATE_WITH_ABLATION` | 12dB per cuboid là tổn hao chuẩn ITU cho ray-through-building |
| `P2-BLACKOUT` | `REJECTED_AS_SHADOWING` | `KEEP_AS_RADIO_SILENCE` | No-network endpoint-only là biểu diễn shadowing thực tế xuyên vùng |
| `P2-ITU-600` | `REFUTED` | `KEEP_WITH_DISCLOSURE` | ITU-R P.1410 bắt buộc mỗi building footprint trung bình 600m² |
| `P2-AOI-PAPER` | `REFUTED_AS_EXACT_FORMULA` | `KEEP_AS_CUSTOM_REWARD` | Yates JSAC 2021 xuất bản đúng hàm 25+6exp(-delay/60) |
| `P2-CCA` | `NOT_PROVEN` | `DEFER` | CCA -82dBm thấp hơn decode threshold -87.58dBm tự động là IEEE bug |
| `P2-DS` | `CONFIG_ASSUMPTION` | `DEFER` | DS mass 0.8 vs sensor Pd0.9 Pf0.1 là bug tự chế không dùng Q1 |
| `P2-SAFEDIST` | `UNPROVEN_AS_VENUE_REQUIREMENT` | `DEFER` | 50m separation và toà nhà lớn sai paper Q1 A* |
| `P2-PLCP` | `CONFIRMED_SURROGATE` | `KEEP_WITH_LIMIT` | No PLCP preamble chuẩn 802.11b và airtime ACK mô hình surrogate |

## 4. Paper/standards đã đối chiếu và giới hạn trích dẫn

| Nguồn gốc thực, venue | Xác nhận có trong nguồn | KHÔNG được quy thành paper này |
|---|---|---|
| [Y. Zeng, J. Xu, R. Zhang, *Energy Minimization for Wireless Communication with Rotary-Wing UAV*, IEEE TWC 2019](https://arxiv.org/pdf/1804.02238); [DOI](https://doi.org/10.1109/TWC.2019.2902559) | Rotary-wing propulsion power với blade profile, induced power, parasite; có giả định bỏ năng lượng do acceleration khi thời gian cơ động nhỏ | Hằng số e_max=180kJ, 220kJ, horizon1000, safe_d50m do paper áp đặt |
| [R. D. Yates et al., *Age of Information: An Introduction and Survey*, IEEE JSAC 2021](https://user.eng.umd.edu/~ulukus/papers/journal/aoi-survey.pdf), [DOI](https://doi.org/10.1109/JSAC.2021.3065072) | AoI Δ(t)=t-u(t), nonlinear age penalties | Chính xác 25+6exp(-delay/60) hoặc first_visit +0.5 của V241 |
| [S. Zhang, R. Zhang, *Radio Map-Based 3D Path Planning for Cellular-Connected UAV*, IEEE TWC vol20 no3 2021](https://ira.lib.polyu.edu.hk/bitstream/10397/107151/1/Zhang_Radio_Map_Based.pdf), [DOI](https://doi.org/10.1109/TWC.2020.3037916) | Vị trí kênh không đồng nhất, radio map và path planning với map đã biết | Bắt buộc hard-code truth obstacle/blackout global vào actor 549D; POMDP không thể học nếu không có oracle |
| [ITU-R P.1410-6 (2023) §2.1.4](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.1410-6-202308-I!!PDF-E.pdf) | Mô hình thống kê morphology α (building land coverage), β (buildings/km²), γ (height Rayleigh parameter) | Một kích thước footprint cố định bắt buộc 600m², hoặc tòa nhà 70–120m vi phạm standard |
| [ITU-R P.2109-2 (2023)](https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.2109-2-202308-I!!PDF-E.pdf) | Building *entry* loss outdoor-to-indoor interface | Công thức universal outdoor-to-outdoor through-building 12dB/K hoặc phải trừ 30–40dB/cuboid ở 2.4GHz |
| [3GPP TR 38.901](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/18.01.00_60/tr_138901v180100p.pdf) | 3D channel models, O2I building penetration components | V241 custom multi-cuboid FSPL×10^(-12K/10) chính là 38.901 |
| [UavNetSim-v1 (2025) upstream](https://github.com/Zihao-Felix-Zhou/UavNetSim) | Tham khảo surrogate MAC/PHY và DCF-like message flow | V241 giả lập đầy đủ toàn bộ lớp PHY 802.11b PLCP; hoặc paper Q1/A* xác nhận mọi timing |

**Phân loại:** IEEE TWC và IEEE JSAC là tạp chí phản biện chất lượng cao, nhưng đánh giá quartile của từng năm/phân loại JCR/Scimago là dữ liệu riêng, không được suy ra xếp hạng CORE A* (dành cho hội nghị). Tuyên bố “các paper Q1/A* đều dùng 5–20m safe distance” và “ITU buộc mỗi tòa 600m²” không được những nguồn trên hỗ trợ.

## 5. Những test đã chạy; nguyên tắc không làm xanh giả

- `tests/test_v242_targeted_contracts.py` trên Vast GPU: **9 passed** ở commit e5b883e7. Sau sửa route-retry trong `b2fccc0e`, CUDA V242+V241 targeted **22 passed / 1 xfailed**, CPU riêng V242 **7 passed / 4 skipped / 1 xfailed**, vì CUDA không có driver trên Sandbox.
- `tests/test_v241_invariants_and_physics.py` trên GPU cùng với bản V242 targeted trước khi thêm xfail: **20 passed** ở commit e5b883e7, trước self-review MAC route-expiry.
- **Regression cuối ở commit source `b2fccc0e`: 218 passed, 14 skipped, 1 xfailed, 75 subtests** trong các bộ chọn theo mức rủi ro, xem `selected_cpu_regression.log`. Chạy riêng các test V165 legacy: **9 passed / 1 FAIL do source SHA**, xem `historical_sha_expected_failure.log`. Trước đó, regression CPU 12 nhóm rộng hơn bao gồm legacy SHA đã cho 94 passed / 6 skipped / 1 fail. FAIL là test `test_old_original_v163_probe_live_runs_on_capture_modified_kernel_with_flag_implicitly_off`: fixture JSON dùng `source_sha256=0dd1bbbc...` để khóa source events_v67 cũ, trong khi source sau fix cuối có SHA `9a6e937e...`; các field event khác vẫn trùng. Đây là **historical code-fingerprint mismatch** không được phép chỉnh fixture để giả green. V242 branch là implementation mới, file lịch sử V163 vẫn chính xác về nguồn cũ. Chạy targeted regression không bao gồm test historical fingerprint để đánh giá chức năng mới, nhưng **giữ bằng chứng fail trong report**.
- `git diff --check` + CPU regression + CUDA integration + real stationary A/B là bằng chứng người dùng có thể tái lập. Không khẳng định tất cả hàng nghìn tests repo pass; kiểm toán theo mức rủi ro, cùng một AI **SELF-REVIEW** không có independent reviewer.

## 6. Hướng tái lập trên Vast từ ZIP

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install 'warp-lang==1.18.0' 'pytest>=8,<10'
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python -m pytest -q tests/test_v242_targeted_contracts.py tests/test_v241_invariants_and_physics.py
python scripts/gpu/audit_v241_reset_stress.py --device cuda:0 --envs 128 --resets 3 --output /tmp/reset.json
python scripts/gpu/audit_v242_physics_energy_ablation.py --device cuda:0 --envs 4 --output /tmp/energy.json
```

Toàn bộ code, `requirements.txt`, config frozen và candidate, Warp test kernels, 2 learner logs, resets 2560, CPU/GPU energy comparison, XFAIL reproduction, claims JSON, ảnh/JSON Warp reset có trong ZIP. Code được thử trong nhánh riêng, không phá source nghiên cứu đã đóng băng.
