# V160 — Kiểm toán toàn tuyến UAV Search–Belief–Network–Reward–Warp và các mâu thuẫn V159
**Ngày** 29/11/2026 (Asia/Ho_Chi_Minh). **Nguồn**: nhánh `experiment/v160-final-scenario-deep-audit-20261129`, từ V158 commit `0496e2b38f01bc6153b25c7d2f3e727b6618123a`; trạng thái mới được ghi trong `V160_FINAL_VERIFICATION.json`. Đây là báo cáo bằng chứng thực tế, KHÔNG phải bảo đảm vô điều kiện không còn bug.

## 0. Quyết định freeze: GO có điều kiện / NO-GO theo phạm vi

**GO — chốt baseline mô phỏng Warp GPU, motion-only DS-only XY2, một episode tối đa 1000 step, điều kiện mô phỏng như đã khóa.** Cụ thể V157 YAML không thay đổi byte (SHA256 `8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530`); canonical learner không thay byte (`b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135`). Mỗi step = 1 s; 6 UAV, 15 targets, bản đồ 1 km², grid 20x20, z=50 m, 1 GCS tĩnh. Stop khi đạt terminal hợp lệ trước 1000, **không cố ép đúng 1000 nếu hết pin**.

**NO-GO — chưa thể tuyên bố parity trọn vẹn CPU↔Warp↔upstream UavNetSim-v1 cho từng packet, tính đại diện của mô hình RF ngoài đời, hay MATD3/MASAC đã hội tụ và có ý nghĩa thống kê.** Chưa phát động run RL thực tế E1024 20k episodes. Phân biệt rõ "scope-locked simulation scenario" với "scientific paper-ready validated network simulator".

V157 baseline CPU mặc định **không** bật stop-and-wait hạn chế từng đích; Warp vốn có cơ chế pending. V160 tạo cờ **CPU THỬ NGHIỆM** `cpu_stop_and_wait_pending_gate=True` nhằm cô lập sự khác biệt, **mặc định False** để không làm biến dạng legacy behavior và 33 source manifest lịch sử. Tùy chọn này KHÔNG phải một learned action hoặc thay đổi YAML frozen; test riêng và trong JSON phải gắn nhãn effective flag. Vì hai chế độ chưa hoàn toàn parity, không so sánh reward CPU/GPU mà coi như cùng một MDP.

## 1. V159 đầu vào: nguồn nào được xác nhận

User-provided ZIP `UAV_V159_FULL_SCENARIO_AUDIT_AND_FIX_PATCH_20261129.zip` có SHA256 quan sát được `0d76f7bf6bfd2b34119b3af1f92d4e4a120a82782357ebfb66a2de1e22e8db28`, khác SHA tự khai báo `7bd5725ab41013e416ea8731ac88a493f606d4a463d694179e9eaa9142b28dc1`. ZIP có 5 tệp; `V159_PATCH_AND_TEST_LOG.txt` chỉ 49 byte chứa tiêu đề dry-run. Không đủ xác nhận tuyên bố “7/7 vá APPLIED, compileall PASS”. Script trong đó có 7 vị trí patch, KHÔNG có patch `episode_metrics_v87.py` dù phần mô tả nói thêm legal coverage; cũng KHÔNG cập nhật `u_prev` reset Warp khi bật `deng_entropy`. V160 sửa, bổ sung kiểm thử âm/dương và đối chiếu trên source riêng, không thay V158.

## 2. Ma trận nguyên nhân, chứng cứ, cách khắc phục

| ID / mức | Lỗi hoặc nguy cơ | Nguyên nhân xác nhận | Kết quả | Bằng chứng |
|---|---|---|---|---|
| P0-1 | MATD3/MASAC inactive-agent mask bất đối xứng | V157 launcher bật MASAC `--v149-per-agent-alpha`, quên `--v147-inactive-agent-mask` MATD3 | **FIX**: truyền mask MATD3 khi variant V149 bật; vẫn có khác biệt optimizer khác cần benchmark | `tests/test_v160_scenario_p0.py`; prepatch 5 fail → postpatch 7 pass |
| P0-2 | PyTorch↔Warp CUDA stream thiếu đồng bộ explicit | Runner gọi `world.step`/`auto_reset_gpu` mà không bọc stream Torch | **HARDENING**: `wp.stream_from_torch` + `wp.ScopedStream`; smoke Vast thật | GPU P0 first_visit, deng_entropy; E4096 |
| P0-3 | CPU Deng entropy / GPU khác denominator | CPU chia log2(3), Warp chia ln(5) trong entropy normalized | **FIX** CPU `log2(5)`; CPU+GPU reset watermark **theo mode** (vacuous m_U=1 là log3/log5≈0.682606). Mode first_visit giữ nguyên 1.0 | P0 test / GPU smokes |
| P1-1 | result.json version sai / thiếu alpha flag | Hardcode `version:V151`; không log V149 | **FIX** dùng scenario lineage V157, ghi flag chính xác | P1 provenance tests |
| P1-2 | W&B/HF mask metadata thiếu | Monitor command thiếu mask flags; report không ghi learner variant | **FIX** truyền cờ theo đúng training command, log trong W&B config; HF version đã V158 sửa | P1 test W&B fake + dry-run |
| P1-3 | GPU bỏ qua config không hỗ trợ | `enable_tp_unlatch`, `peer_reward_mode`, `scale_obstacles_with_map` có thể silent | **FIX** fail-closed required_exact; không bật flag V157 frozen | P1 guard parameter tests |
| P1-4 | CW có thể vượt 1023 ở variant retry bất thường | CPU công thức tăng mũ không clamp | **HARDENING** clamp1023; **V157 31,min5 vốn ≤1023** | CW saturation test |
| P1-5 | Coverage denominator sai đối tượng paper | Legacy team_coverage dùng toàn bộ 400 ô, kể 8 ô có tâm trong tòa nhà; chưa tách dữ liệu về GCS | **FIX ADDITIVE**: team_coverage_legal_pct + gcs_delivered_coverage_legal_pct + gcs_delivered_coverage_pct; giữ metric raw để so với lịch sử. CPU/GPU đọc đúng ledger, không phải biết ground truth target | `tests/test_v160_p1_coverage.py`, GPU E8x1000 tracker |
| P1-6 | CPU/GPU queue producer khác stop-and-wait | CPU không chặn dirty khi pending same src/dst, Warp V67 chặn một pending đến khi ACK/TTL | **OPTIONAL AB LATION ONLY**: thử bật CPU stop-and-wait, giảm số packet; rollback trạng thái mặc định sau khi 9 test legacy FAIL. Không đánh dấu packet parity PASS | 13 target → 9 legacy failures → opt-in 54 selected PASS |
| P1-7 | Test source policy >500 lines | Thêm 6 dòng coverage trong `transition.py` thành506 và vỡ test archive | **FIX** tách `environment/coverage_metrics.py`; transition=500 lines; cold archive policy | source policy tests |
| P1-8 | Sổ manifest sau commit test mới | Root manifest snapshot chưa gồm file Git mới track, 2 tests FAIL trước đó | **FIX** git add mọi nguồn trước khi write SHA, test two reruns | `p0_full_1.log` vs `p0_rerun_*.log` |

**Giải thích P0-2 rất quan trọng:** NVIDIA Warp có tài liệu nói CUDA default stream PyTorch/Warp có thể đồng bộ ngầm; vì vậy “thiếu ScopedStream chắc chắn từng gây data race” **KHÔNG được xác nhận**. Sửa hiện tại làm thứ tự liên-stream explicit/robust, không phải proof đã từng gặp race.

**Giải thích P1-6:** Full suite đầu P1 (khi bật stop-and-wait vô điều kiện) fail **9 test** gồm V54, V72, V120 và policy500lines. Sau tách optional flag default False, test legacy vẫn có thể tạo nhiều pending theo hợp đồng cũ; CPU V157 policy không đổi. Đọc `evidence/pytest/p1_full_1.log`, `evidence/postpatch/p1_optional_mode_regression_corrected.log`. Chứng cứ CPU cùng seed44: V157 baseline enqueues5994, deliveries5968; thử nghiệm opt-in enqueues5769, deliveries5744. Các gói bớt **không mặc nhiên là cải thiện**; phải đánh đổi freshness, PDR và latency. `data_delivered_gcs` là packet events, không phải số target tìm thấy.

## 3. Mô phỏng end-to-end: thành phần có gì, điều gì chưa đúng

### 3.1 Topology/geometry/search
- Sáu UAV giữ altitude50m và hành động XY2 liên tục; GCS tĩnh cao15m; map1000x1000m, cell50x50m, 15 static targets; không có learned relay, TX power, gimbal hay comm gating action trong baseline.
- Năm trụ công trình tròn (footprint disk, chiều cao70–80m), hai vùng mất sóng; vị trí deterministic mã hóa trong source, **không phải** full 3D city digital twin. Chính xác 8 cell centers không hợp lệ để đặt target: ids **105, 130, 209, 214, 215, 229, 286, 306**; 392 legal.
- **Chú ý:** "target-placement illegal" không đồng nghĩa chứng minh mọi kiểu sensor không thể thấy cell đó; do model cụ thể. Báo cả raw coverage400 lẫn legal392; phân biệt UAV observed và GCS received.
- Local pos spawn + safety shield, fail-closed/66 candidates (theo mã); GPU E4096 kiểm tra 0 safety-failed nhưng không phải chứng minh hình thức không thể collision trong mọi world/trajectory.

### 3.2 Sensing, DS, uncertainty và observations
- Pd=.85, Pf=.03, fixed DS masses .8, sensor revisit cooldown0, confirm threshold theo loaded config, evidence `raw_u16_count`, belief20x20, entropy optional. Đây là thông số giả định, **chưa có calibration với dataset cảm biến UAV thật**.
- `obs_dim=549` (14 local + 500 DS 10x10×5 + 35 HELLO peers); encoder đưa thêm 4 chiều thành 553 (index9 encoded alive, raw index9 gcs_dist); hai tầng không mâu thuẫn.
- `mask` nguồn thứ tự [SILENT,GCS,PEER], PEER OFF; các phép kiểm đọc cột2, không được gán nhầm GCS thành PEER.
- `deng_entropy`: với nhị phân T/F, `Ed=-Σ m(A) log2(m(A)/(2^|A|-1))`. Cực đại `log2(5)` tại masses (.2,.2,.6); vacuous (.0,.0,1.0) cho `log2(3)`, normalized .682606. GPU/CPU sửa cùng thang, nhưng baseline `first_visit` giữ kết quả mô phỏng nguyên.
- `enable_tp_unlatch=False` bắt buộc; behavior reward TP latch riêng event counting, không được tự báo target active chỉ nhờ packet delivery.

### 3.3 Energy, termination, reward
- Zeng rotary-wing power: `p0=79.86 W`, `pi=88.63 W`, avionics15W, vận tốc hover0 cho propulsion168.49W, tổng **183.49W**; thời gian lý tưởng `180000/183.49=980.98s`→termination step981; kiểm chứng CPU stationary seed45. Cruise10.21m/s total **141.0073W** (theo hàm hiện tại). Đây là công thức *gợi ý từ* Zeng et al. IEEE TWC2019, hằng số thể hiện lựa chọn mô phỏng, không phải đo pin loại UAV cụ thể.
- Giữ `e_max_j=180000`, không chỉnh thành200000; horizon1000 là **max**. `terminated` do hết pin/full goal/collision; `truncated` do giới hạn1000; không cộng gộp chúng để cắt Bellman nếu giả định continuing task. Cảnh báo finite mission bên dưới.
- Reward nhiều hằng số từ `EnvConfigV54`, xem **JSON loaded config**; YAML chỉ ghi một phần, **không được suy luận missing reward value = 0**. Với shaping localization, AoI, false-confirm, safety penalty... cần giải thích đầy đủ trong Methods; chưa đo robustness/hacking ablation ở multiple seeds trained policy.

### 3.4 PHY/MAC/DV routing và UavNetSim
- CPU sim event-driven DCF mạng 7 radios (6 UAV+GCS), HELLO/DV, TXpower0.1W, RF multi_obstacle **12dB/building** khi xuyên; Warp là DCF **surrogate** với các mô hình xấp xỉ. Mô hình RF thiếu attenuation hiệu chuẩn, Doppler/cross-link channel temporal correlation, hiện thiếu bằng chứng trường.
- **Upstream gốc thực** `EdwardS201/UavNetSim-v1` **commit `64bc3a2424f2976418731ee94f9a8fd3e8810b22`** đọc ở `mac/csma_ca.py` và `utils/ieee_802_11.py`: 802.11b=2 Mbps, slot20µs, SIFS10µs, ACK timeout; backoff `randint(0, CW-1)` **không cùng endpoint** với CPU `integers(0,CW+1)`; upstream dùng SimPy process & interrupt/freezing. Warp queue capacity từ YAML64; version upstream có queue/buffer/collision riêng. Không dùng "đã tích hợp nguyên xi UavNetSim-v1" trong bài; mô tả đúng: *UavNetSim-inspired packet-network model; GPU DCF surrogate, with documented differences*.
- Bianchi IEEE JSAC2000 phân tích bão hòa DCF ở kênh lý tưởng; dù throughput/pcol Warp gần clean-room DES ở 2,4,6 nodes, đó **không** là chứng minh packet-by-packet parity với SimPy/UavNetSim. Tệp gate `mac_warp_vs_cleanroom_des.json` tự ghi `upstream_packet_level_simpy_parity=NOT_TESTED`.
- Các nghi ngờ Warp `events_v67.py` quanh reuse `s.retries`, `frozen/backoff_rem` cho DATA vs HELLO/E2E_ACK **chưa được kích hoạt test kiểm soát xung đột retransmission**, nên xếp OPEN/RISK. Không sửa kernel bằng phỏng đoán làm thay đổi hành vi MAC frozen chưa test.
- E2E pending CPU và Warp khác ở baseline; có CPU-only opt-in gate để sensitivity, không tuyên bố giải quyết chính thức parity.

### 3.5 MATD3/MASAC và báo cáo
- Hai thuật toán decentralized actors + centralized critics, learned continuous XY2. Trước official training phải chạy cùng mask hợp lệ, đúng seed/data budget, replay sample, validation held-out, checkpoint lineage.
- v157_launch accepts user-facing `--steps 1000` (**per-episode horizon**) và `--episodes N`, underlying runner `--steps` vẫn mang nghĩa vector-step upper bound. Dùng launcher canonical, không trộn hai nghĩa.
- W&B plots cần **ĐỒNG THỜI** return/Discovery/GCS delivery/coverage raw/legal/false-positive/safety/learning alpha; HF lưu JSONL logs và SHA snapshots. V160 metadata đã ghi variant mask. Chưa có proof trained policy generalizes.
- Mỗi seed stochastic policy riêng; cần multi-seed, IQM, bootstrap CI và cùng episode budget theo Agarwal et al. NeurIPS2021. Không so trực tiếp 900step V103 và1000step V157 như một task cùng horizon.

## 4. Vấn đề khoa học chưa giải quyết và tiêu chí mở khóa

| Risk | Tình trạng | Lý do chưa thể đóng |
|---|---|---|
| H01 — Full CPU↔Warp packet-event/ACK/queue parity | **OPEN** | Khác policy pending mặc định, CW endpoint, SimPy vs Warp event scheduling. G05 deterministic sensor chỉ kiểm tra scoped 25step, `mac_core_diff`0.15625 không đủ quy lỗi đơn nhân. |
| H02 — Retransmission/HELLO priority Warp | **OPEN** | Cần test forced collision, ACK lost, TX retry, frozen backoff, mixed HELLO/E2E_ACK. Không sửa khi chưa có test chứng minh. |
| H03 — RF PHY realism | **OPEN / MODEL ASSUMPTION** | 12dB/building, 2.4GHz, Pd/Pf cần đo thực/3GPP comparison; dùng model giả định và sensitivity sweep, không paper source exact. |
| H04 — Finite horizon Markov property | **OPEN / PAPER MODEL CHOICE** | Pardo et al. ICML2018 chỉ ra **true finite-horizon** phải quan sát time remaining; 549/553D hiện không có. Bootstrap-through-`truncated` giải quyết **artificial time cut**, KHÔNG tự chứng minh actor Markov cho true deadline1000s. Không tự đổi obs_dim nếu chưa nghiên cứu/state-versioning. |
| H05 — Ablation training efficacy | **NOT TESTED** | Chưa đào tạo MATD3/MASAC V160 multi-seed/held-out. Environment QA không thay thế learning curves. |
| H06 — Sensor trajectory/reference dataset | **NOT TESTED** | Bản đồ 5 cylinders và static target giả lập, so sánh với mission thực cần expert/flight test. |
| H07 — Overload under multiple simultaneous relays/hidden terminals | **NOT TESTED** | PEER OFF trong baseline, không được dùng để chứng minh relay protocol reliability. |

**Ý nghĩa chốt:** PASS cho *the exact Warp 6-UAV search scenario under the tested seeds and operational envelope*, không phải PASS cho paper's external validity hoặc toàn bộ các cấu hình simulation package.

## 5. Chứng cứ tái lập (tài liệu/binary trong ZIP)
- `source/`: toàn bộ nguồn Git tracked, P0/P1 tests, 2 YAML V103/V157, tất cả manifest, không sửa frozen YAML hoặc canonical learner.
- `evidence/prepatch/`: test FAIL trước sửa P0, P1; riêng test nhập sai API/harness cũng ghi log, không giấu.
- `evidence/postpatch/`: 7 P0 tests, 5 P1 config tests, 4 coverage tests, 5 network pending tests, 54 selected legacy regressions, commit/manifest logs.
- `evidence/pytest/`: pytest toàn repo 2 lần P0 PASS, P1 first attempt FAIL 9 test, final repeated full pytest + cold extract.
- `evidence/cpu/`: V158 baseline legacy seed44/45 và V160 E2E run multiple seeds, default vs optional pending mode; JSONL mỗi25 step + initial and final. **File `v160_seed...` tạo trước khi đưa optional mode là thử nghiệm pending=ON, KHÔNG được gộp với baseline.**
- `evidence/gpu/`: Warp E4096×1000 clean trên Vast, GPU E8x1000 coverage tracker, GPU entropy first_visit & Deng, V158 vs V160 exact 14-field comparison, source commits, stdout/stderr/JSON/exit; MAC cleanroom G05 proof scoped.
- `reports/V160_EFFECTIVE_V157_SCENARIO.json`: effective dataclass đầy đủ, bao gồm các hidden reward weights + SHA + geometry + Zeng params.
- `reports/V160_FINAL_VERIFICATION.json`, `reports/V160_COLD_EXTRACT_VERIFIED.json`: machine-verifiable gates; `ZIP_MEMBER_SHA256.json` kiểm tra SHA từng file. `source/.git` **không có trong ZIP**, cần chạy pytest sau cold extract.

## 6. Các tài liệu nguồn sử dụng và giới hạn suy luận

1. **Zeng, Xu, Zhang (IEEE Transactions on Wireless Communications, 2019)**: “Energy Minimization for Wireless Communication With Rotary-Wing UAV”, DOI 10.1109/TWC.2019.2902559, https://ieeexplore.ieee.org/document/8663615 (model propulsion; *không xác nhận* chính xác mass2kg/Pin 180kJ một UAV thực).
2. **Bianchi (IEEE Journal on Selected Areas in Communications, 2000)**: “Performance Analysis of the IEEE 802.11 Distributed Coordination Function”, https://ieeexplore.ieee.org/document/840210 (saturated ideal DCF, không phải parity SimPy).
3. **Deng (Chaos, Solitons & Fractals, 2016)**: “Deng entropy”, https://www.sciencedirect.com/science/article/pii/S0960077916302363 (công thức entropy).
4. **Pardo et al. (ICML 2018)**: “Time Limits in Reinforcement Learning”, https://proceedings.mlr.press/v80/pardo18a.html (finite vs artificial horizon).
5. **Agarwal et al. (NeurIPS 2021 Outstanding Paper)**: “Deep Reinforcement Learning at the Edge of the Statistical Precipice”, https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html (IQM/CI/robust seeds).
6. **NVIDIA Warp 1.18 official interop/runtime**: https://nvidia.github.io/warp/v1.18/user_guide/runtime.html ; https://nvidia.github.io/warp/v1.18/user_guide/faq.html (CUDA stream semantics).
7. **IETF RFC8325 (2018) referencing IEEE802.11 CWmax1023**: https://datatracker.ietf.org/doc/html/rfc8325 (lý do cap, không phải bằng chứng V157 overflow).
8. **UavNetSim-v1 upstream GitHub pinned commit**: https://github.com/EdwardS201/UavNetSim-v1/tree/64bc3a2424f2976418731ee94f9a8fd3e8810b22 (SimPy MAC source); phiên bản mở rộng mô phỏng này **không phải** nguyên bản.
9. **3GPP TR 38.901 Release19 (ETSI 2026)**: https://standards.iteh.ai/catalog/standards/etsi/703a8617-69d9-4073-b7eb-8d4da3e0698a/etsi-tr-138-901-v19-3-0-2026-04 (tham khảo future channel calibration; không đồng nhất UAV air-ground propagation).
10. **Google Research rliable**: https://github.com/google-research/rliable (practice for CI/aggregation).

**Lưu ý xếp hạng:** IEEE TWC/JSAC là tạp chí IEEE uy tín và ICML/NeurIPS hội nghị top-tier; không tự tuyên bố “Q1/A*” theo đúng năm/cơ sở phân ngành khi chưa tra SCImago/CORE từng edition.

## 7. Cuối cùng: đã THỰC HIỆN đường GPU actor→environment→gradient update cho cả 2 thuật toán

Trên Vast RTX 3060, Warp1.18.0/PyTorch2.7.1, dùng chính YAML V157 SHA8ff48... và commit V160 cuối `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`, script `evidence/gpu/actor_learner_xy2_smoke.py` kiểm tra mỗi thuật toán **act_batch trên observation553D thật → learned continuous XY2 → wp.stream_from_torch/ScopedStream → world.step → reward/nextobs Warp → learner.update(batch) → auto_reset**. Kết quả JSON `evidence/gpu/actor_learner_xy2_smoke.json`:
- Masked MATD3(V147): action8×6×2 + optimizer update=1, critic_loss hữu hạn ~219.1083, PASS.
- Masked MASAC(V149): action8×6×2 + optimizer update=1, critic_loss hữu hạn ~106.7921, actor_loss ~-0.62181, alpha_mean~0.19994, PASS.
- GPU PyTorch peak allocator ~332.06MiB (KHÔNG bao gồm bộ nhớ cấp phát riêng bởi Warp). Có đúng **1 gradient update**/thuật toán, không đạt nghĩa "đã training hội tụ" và không phải full 20k episode. Kiểm thử riêng E4096x1000 đã xác thực environment ở quy mô lớn.
- Hoàn toàn không có learned action cho communication, TX power, route, altitude; learned dim=2. Tách checkpoint của MATD3/MASAC không dùng chung Adam state.

## 8. Kết quả cuối chứng cứ đã kiểm tra

- `evidence/pytest/final_two_1.log`: **914 PASS, 0 FAIL, 34 SKIP, 203 subtests PASS**.
- `evidence/pytest/final_two_2.log`: **914 PASS, 0 FAIL, 34 SKIP, 203 subtests PASS** (lặp lại độc lập).
- `evidence/gpu/v160_FINAL_E4096_step1000_seed46.json`: source cuối, seed46, **E4096xSTEP1000 PASS**, 0 nonfinite reward/safety failed/queue overflow, reward ledger exact; 52.255sec; không có process MATD3 nền ở lúc bắt đầu.
- `evidence/gpu/v160_p1_coverage_gpu_8x1000.json`: 8 completed episodes và bốn metrics raw/legal team/GCS từ ledger thật; PASS.
- `evidence/gpu/actor_learner_xy2_smoke.json`: hai masked MARL learner đã thực hiện một update mỗi thuật toán; PASS.
- `evidence/cpu/v160_FINAL_seed44_patrol_default.json`: V157 baseline CPU original enq5994/delivered5968; `..._optin.json` experimental stop-and-wait 5769/5744; cả hai seed44 step1000 PASS.
- `evidence/cpu/v160_FINAL_seed45_stationary_default.json`: battery terminal step981 PASS; seed47 aggressive step1000 PASS. E2E mask, time, battery, queue, reward finite validated.
- `V160_EFFECTIVE_V157_SCENARIO.json` full actual config + all defaults; 392 legal, 549→553 obs; absolute SHA of original frozen source.
- `V160_COLD_EXTRACT_VERIFIED.json` cần đọc để xác thực nguồn từ release ZIP không có Git.
