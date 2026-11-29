# V161 — Báo cáo kiểm toán cuối V157/V160 trước Pilot và training đa seed
Ngày kiểm toán: 29/11/2026 (Asia/Ho_Chi_Minh). Nguồn Git: `truongdaoanhduy/uav_network`.

## 0. Bản gốc được khóa và giới hạn tuyên bố
- Kịch bản **scope-frozen**: Git tag `scenario-v157-v160-frozen-20261129` trỏ **đúng V160 commit `2becd5ebfc2b7804abf0c6807faf22cdd0f2600f`**. V161 code corrections ở riêng `experiment/v161-validation-stream-actor2-gate-20261129`, commit `9f1628e276703808a94f8bffbc173fa1c8c0f896`.
- YAML V157 `scenario_v157_ds_only_1km_step1000.yaml` SHA256 **8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530**. Canonical learner `canonical_continuous.py` SHA256 **b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135**. Giữ nguyên từng byte.
- **GO — về khả năng tái lập mô phỏng motion-only, DS-only, hai learned actions XY, mạng DCF surrogate trên Warp trong envelope đã test.** Không có quyền suy ra “không còn bug” mọi khả năng hoặc đồng nhất vật lý thực/SimPy UavNetSim-v1. **NO-GO** cho tuyên bố full packet parity, hiệu chuẩn RF ngoài trời, hay MATD3/MASAC đạt hội tụ và hơn baseline heuristic qua đa seed. Chưa chạy 2.000/20.000 episode training chính thức.
- Original V160 full source+298 chứng cứ+25 báo cáo **nằm nguyên trong ZIP V160** kèm gói release này; V161 bổ sung mã riêng, log trước/sau, kết quả GPU thực, CPU và test giải nén sạch.

## 1. Mỗi sửa lỗi, căn nguyên và bằng chứng độc lập
| Gate | V160 ban đầu | V161 và quyết định | Test/code |
|---|---|---|---|
| P0-EVAL-STREAM | Held-out `evaluate_policy_heldout()` gọi `world.step(wp.from_torch(...))` không explicit stream Torch | **FIX:** dùng `wp.stream_from_torch(torch.cuda.current_stream(act_cont.device))` và `wp.ScopedStream` quanh GPU step; giữ nguyên CPU branch; CUDA non-default stream eval trên RTX 3060 **PASS** | `scripts/gpu/episode_metrics_v87.py`; `tests/test_v161_eval_stream_and_guard.py`; `v161_actor2_heldout_gpu.json`. Rủi ro synchronization được harden, KHÔNG khẳng định V160 đã thực sự xảy ra race |
| P1-PARAM-VALIDATE | `GPUWorldV79Params(enable_tp_unlatch=True).validate()` **không raise**, có thể né `from_scenario(required_exact)` | **FIX:** fail-closed trực tiếp trong `validate`, 0 thay đổi YAML/dynamics baseline | `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py` |
| P1-GPU-ACTOR-POLYAK | V160 smoke chỉ chạy `learner.update` một lần nên MATD3 với `policy_delay=2` chưa train actor / Polyak | **TEST EXPANSION, NOT ALGORITHM PATCH:** GPU chạy 2 updates MATD3/MASAC, xác nhận actor parameter thay đổi và `target=old*(1-tau)+new*tau`, E8 held-out nondefault CUDA stream 1000 steps/episode. V161 V147 update đúng | `scripts/gpu/v161_training_path_smoke.py`, `evidence/gpu/v161_actor2_heldout_gpu.json`. MATD3 step1 không có actor_loss, step2 có; Polyak maximum abs err ~3.725e-9 |
| P1-GRAD-FORENSICS | `forensic.optimizer.jsonl` trước đó chỉ log loss/alpha, **không có grad_norm** dù đề xuất Pilot nói theo dõi | **FIX OBSERVABILITY ONLY:** opt-in `critic_grad_norm_l2` mọi update, `actor_grad_norm_l2` chỉ các lượt actor thực sự backward, `actor_grad_updated` flag; tính hậu-backward không đổi optimizer/reward | `scripts/gpu/v161_optimizer_forensics.py`, `run_v151_episode_rollout.py`, `tests/test_v161_optimizer_forensics.py`. Khi bật forensic có thêm GPU sync/overhead, chưa benchmark riêng overhead |
| GATE-TRAIN-FLOW | E8/1-update có thể che tensor shape B2048 và CPU memory constraints | **NEW TEST:** E1024 env, CPU-only FP32 R500K đúng 12.409GiB nominal, minibatch2048, 3 Warp vector steps/3072 transitions, 2 optimizer updates cho mỗi alg. Không giảm actor/critic widths hoặc sửa canonical | `scripts/gpu/v161_e1024_replay_500k_microbench.py`; `evidence/gpu/v161_e1024_r500k_b2048.json`. RAM full 500k chưa bị chạm hết |

**Trước sửa:** test mới `v161_3_gates_before_patch.log`: 2 FAIL (stream, validate), 1 PASS (masked TD3 two-update behavior). **Sau sửa:** `v161_3_gates_after_patch.log` 3 PASS; `v161_grad_norm_test.log` 2 PASS; `v161_selected_before_commit.log` 21 PASS. Log đầy đủ giữ nguyên, không sửa nhãn FAIL.

## 2. Toàn bộ kịch bản: source thật và câu hỏi khoa học
| Mảng | Thông số hiện hành | Độ tin cậy và giới hạn |
|---|---|---|
| Map / geometry | 1000×1000m, 20×20 cells (50m/cell), 5 circular building cylinders và 2 blackout regions; 392 cell-centres cho phép đặt target, 8 bị loại (IDs 105,130,209,214,215,229,286,306); GCS **tĩnh** | Abstract parametric city, chưa phải urban 3D GIS calibrated, không gọi 8 ô “không bao giờ quan sát được” trong mọi mô hình |
| Swarm & action | 6 UAV cố định altitude 50m, `v_max=15m/s`, `a_max=5m/s²`, 2 learned continuous XY commands per UAV, nỗ lực tránh va chạm bằng 66 candidate shield, min separation50m | Mỗi UAV có thể bị shield thay đổi vận tốc thực tế; policy không trực tiếp chọn TX power, relay, gimbal, route, z |
| Targets / sensors | 15 static targets, radius FOV50m, `Pd=.85`, `Pf=.03`, confidence masses .80/.80, confirm .90, uncertainty .20 | Các tham số cố định chưa hiệu chuẩn từ camera thật; sensing conditional independence per 1s update là assumption; repeated DS fusion có thể quá tự tin |
| Belief DS | DS-only (Dempster–Shafer), map20×20; `raw_u16_count`, `ds_aoi_eta=0` tránh decay cho static target; reward exploration `first_visit`; `deng_entropy` là tùy chọn khác | Không có Bayesian log odds trong đường active; Deng CPU/GPU đã hợp nhất ở V160, nhưng không đồng nhất DS entropy với xác suất đúng nếu chưa chứng minh |
| Observation | raw549D → actor encoded553D; raw index9 là GCS distance, encoded index9 là **alive**; adds 3D route mask | Actor không có `time_to_go`; true finite horizon MDP vs time-limit artificial cần giải thích riêng (Pardo ICML 2018) |
| Energy & termination | 180kJ; Zeng rotary-wing static `P_hover=168.49W + 15W avionics`, hover hết pin ~step981; horizon1000 max; CPU stop on all depleted | Không có acceleration energy; `terminated` khác `truncated`, không thay YAML để “bắt ép đủ 1000” |
| RF / routing / MAC | 6 UAV +1 GCS tĩnh, 0.1W TX fixed, 12 dB per obstructing building, `CWmin31`, `CWmax1023`, 5 retries, MAC queue64, TTL10s; periodic HELLO/DV, event-driven DATA/GCS; PEER dissemination OFF, data-mule OFF | GPU là 802.11-DCF-inspired *surrogate*, không phải upstream SimPy UavNetSim-v1 exact packet-event implementation; cross-CPU stop-and-wait pending mismatch default **OPEN** |
| Reward | TP delivery `+25`, false `-12.5`, FP hold `-0.1`, AoI weight6, first-visit exploration weight.5, safety failure penalty100, shield intervention weight.2; other defaults in V160 effective config | Reward weights là design choices; phải báo reward components / false confirmation; không suy ra ưu việt algorithm qua vài seed |
| Algorithm | masked V147 MATD3 (policy_delay2) & masked V149 MASAC (per-agent alpha), actor decentralized / centralized critic; gamma .99, tau .005, MSE critic, no grad clip; uniform random TD3 warmup131072 transitions | Fairness phải đối chiếu terminated masks, exploration, updates/sample count và evaluation seeds. Một bước optimizer không chứng minh hội tụ |

## 3. Hai nhầm lẫn nguy hiểm trước training dài hạn

### 3.1 Replay “Half-Episode Wave Aliasing” là rủi ro có căn cứ, **CHƯA phải bug được chứng minh**
Replay V161 là `CPUOnlyReplay(DerivedStateTensorReplay)` dạng ring FIFO, lấy mẫu random đồng đều trên các transitions còn trong buffer. Với tất cả 6 UAV/đội:
- **E1024,R500K:** 488.28125 vector steps, ~48.828% episode1000.
- **E512,R500K:** 976.5625 vector steps, **không chứa trọn 1000**.
- **E1024,R1M:** 976.5625 vector steps, **cũng không trọn**.
- **E512,R512000:** lý thuyết 1000 vector steps, vừa một episode đồng bộ.
- **E1024,R1024000:** lý thuyết 1000 vector steps, vừa một episode đồng bộ.
- `v157_launch.py:preflight` khóa **E1024/B2048/R500000** và `v155_cli/v151.py` riêng khóa replay500000: thay E/R phải sang ablation branch, không thể chạy chỉ bằng đổi flags. `E512` cũng tăng optimizer updates / data transition nếu giữ `updates_per_step=4`: từ 4/1024 lên 4/512, mất fairness nếu chỉ matching episodes.
- Nếu UAV hết pin trước 1000 hoặc selective auto-reset bất đồng bộ thì replay có thể đa pha; chỉ bằng training logs mới biết có oscillation period1000 hay không. Cần thêm phase histogram/age buckets và so `critic_loss`/validation return / gradient norm theo vector step.
- Cấu hình FP32 `12.409 GiB` là **định mức allocation** của R500K, nhưng microbench mới ghi 3072 transitions, không chứng minh tốn/đã thử đủ RAM khi buffer saturates. Vast preflight `available ≈26.625 GiB` và reserve4 GiB; GPU RTX3060 12GiB, replay nằm CPU. Không lấy 52.255s cho E4096×1000 như ước lượng training: benchmark chỉ môi trường, **không có backprop, replay transfer, validation/W&B/HF**.

### 3.2 V160 `forensic.optimizer.jsonl` trước sửa **không ghi grad_norm**
Đây là lỗ hổng quan sát thật. V161 ghi `critic_grad_norm_l2`, và chỉ khi có `actor_loss` mới ghi `actor_grad_norm_l2` (MATD3 chậm actor delay2). Số đo là gradient cuối backward có thể đã bị clipping nếu `grad_clip_norm>0`, nhưng baseline `grad_clip_norm=0` nên là norm chưa clip. Thêm thông tin chỉ khi flag `--forensic-optimizer-log`; numerical learning path không bị đổi. Overhead này chưa được đánh giá riêng trong training dài.

## 4. Mạng: chưa xóa được mọi xung đột
1. **CPU↔Warp E2E pending mismatch:** CPU V157 default cho nhiều same-destination DATA pending; Warp V67 gating một per-src/dst, khiến số gói seed44 trên CPU default **5994 queued GCS / 5968 delivered GCS** và CPU opt-in stop-and-wait **5769 enqueued / 5744 delivered**. Tên trường `data_enqueued_gcs` ≠ `data_delivered_gcs`; giảm gói không đồng nghĩa tăng hiệu năng.
2. **MAC retransmission tests:** Warp `events_v67.py:301–347` sắp priority HELLO/E2E_ACK và dùng retries/frozen/backoff state per-radio. Chưa có forced-collision/ACK loss *packet trace* đối chiếu chính upstream SimPy; không tự sửa kernel và không tuyên bố parity full.
3. **RF model:** `multi_obstacle` cộng 12dB theo tòa nhà trên link và fixed noise/CCA; không phải trường đô thị đo thực, không tự tuyên bố tương đương 3GPP TR38.901 UAV-AV calibration.
4. **PEER OFF không phải mạng OFF:** periodic HELLO/DV, GCS DATA, MAC ACK, E2E ACK và routing rule-based vẫn hoạt động. Nói “motion-only RL over event-driven communications”, không phải joint trajectory/communication RL.

## 5. Proof chính xác và trạng thái acceptance
- Code source Git V161 + patch V160→V161 (đã giữ nguyên V157 YAML, canonical learner).
- Test trước/sau (2 FAIL/1 PASS → 3 PASS), GPU MATD3 actor-delay2 Polyak, MASAC alpha updates, heldout 8 full 1000-step episodes trên non-default torch stream, exact E1024/R500K/B2048 microbench.
- Full V161 repeat pytest, CPU 3 seeds và E4096×1000 GPU clean đang đo độc lập, results trong `report/V161_MACHINE_VERIFICATION.json`, raw logs dưới `evidence`. Trước khi công bố PASS, bắt buộc kiểm tra exit files và source SHA.
- Original V160 ZIP (hash1e87ba... đã xác thực ở V160) chứa **990 mục gốc**, được giữ lại bất biến cho forensic provenance.
- Tests có `34 skipped` trên Ubuntu (nhiều CUDA/opt-in), vì vậy không dùng “0 failed” để khẳng định mọi kernel CUDA đã được unit-test; các GPU standalone gates trên Vast là bước bổ sung.

## 6. Nguồn khoa học đối chiếu và phạm vi tác dụng
1. Zhang et al. (2024), IEEE Transactions on Intelligent Vehicles, “Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps” — DS uncertainty & target maps, https://ieeexplore.ieee.org/document/10388472 . **Bối cảnh cảm biến/search**; không mặc nhiên xác minh network UavNetSim.
2. Zeng, Xu, Zhang (2019), IEEE Transactions on Wireless Communications, “Energy Minimization for Wireless Communication With Rotary-Wing UAV”, DOI 10.1109/TWC.2019.2902559, https://ieeexplore.ieee.org/document/8663615 . **Cơ sở công thức propulsion**, không hiệu chuẩn pin180kJ.
3. Bianchi (2000), IEEE Journal on Selected Areas in Communications, “Performance Analysis of the IEEE 802.11 DCF”, https://ieeexplore.ieee.org/document/840210 . **Cơ sở DCF lý tưởng**, không chứng minh Warp packet parity SimPy.
4. Upstream UavNetSim-v1, ICCC2025, https://github.com/EdwardS201/UavNetSim-v1 . **Đối chiếu source MAC/PHY**, không claim copy nguyên simulator.
5. Pardo et al. (ICML2018), “Time Limits in Reinforcement Learning”, https://proceedings.mlr.press/v80/pardo18a.html . **Time-to-go của true finite-horizon**, khác artificial truncation bootstrap.
6. Agarwal et al. (NeurIPS2021 Outstanding Paper), “Deep Reinforcement Learning at the Edge of the Statistical Precipice”, https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html . **IQM, 95% stratified bootstrap CI cho multi-seed**.
7. NVIDIA Warp official PyTorch interoperability, https://nvidia.github.io/warp/latest/user_guide/interoperability/pytorch.html . **scoped stream của torch/warp zero-copy**.
8. IEEE TVT2024, “Dynamic Multi-UAV Path Planning for Multi-Target Search and Connectivity”, https://doi.org/10.1109/TVT.2024.3363840 . **Related search/connectivity**, không có nghĩa V157 có learned connectivity action.
9. “Handling of Dependence in Dempster–Shafer Theory”, https://onlinelibrary.wiley.com/doi/10.1002/int.21695 . **Cảnh báo DS evidence dependence**; cần citation/ablation nếu reviewer hỏi repeated 1-second independent assumption.
10. ETSI 3GPP TR38.901 Rel19 (2026), https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.02.00_60/tr_138901v190200p.pdf . **Phương án so sánh channel**, chưa cài trong V157.
11. Electronics (2026), “AoI- and DS-Enhanced Cooperative Search for Multi-UAV Systems Under Spatially Structured Communication Constraints”, https://www.mdpi.com/2079-9292/15/9/1875 . **Related AoI/DS/comm awareness**; chưa tự xác minh Q1 ranking đúng theo năm/bảng phân ngành.
12. Zhang et al. (2024), Drones, “Multiple UAV Reconnaissance and Search with Limited Communication Range Using Semantic Episodic Memory in Reinforcement Learning”, https://www.mdpi.com/2504-446X/8/8/393 . **Related MARL limited communication**, không chứng minh mạng chính xác packet-level.

Các venue IEEE TWC/T-IV/TVT và ICML/NeurIPS có tiếng; chữ “Q1/A*” chỉ nên ghi khi đối chiếu Scimago/CORE theo từng năm/phân ngành, không tự gán nhãn cho paper.

## 7. Trình tự Pilot chính thức (CHƯA tự chạy)
1. Đọc `V161_MACHINE_VERIFICATION.json`, frozen tag V160, logs GPU/CPU, bảo đảm output/archive đủ.
2. Pilot MATD3 và MASAC cùng seed44, trước tiên 2.000–3.000 completed episodes, validation cách 1.000 train episodes, heldout seed244, gradient L2 forensic enabled; **xuất progress/optimizer/reward JSONL và W&B**, HF archiving if authorized credentials available.
3. Nếu xuất hiện periodic replay aliasing, tạo ablation riêng với replay phase coverage; **phải sửa cả launcher hard constraints**, không tự thay V157 YAML; giữ optimizer step budget tương đương khi đổi E.
4. Training chính thức ít nhất năm seeds [44,45,46,47,48], matched **environment transitions, optimizer updates**, separate heldout independent from validation. Tổng hợp IQM, bootstrap confidence interval và distribution/profile; report error bars/FPs/network AoI, không chỉ reward.
