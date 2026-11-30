# V170 — Final independent re-audit on NEW Vast NVIDIA GPU (2026-11-30)

## Verified source, freeze and machine
- Project: https://github.com/truongdaoanhduy/uav_network V169 commit 27399ca89f0b7549dc453f4081a8fec92f6eced5. V170 adds only provenance parity gate, tests and report. Six frozen baseline YAML/learner SHA256 values unchanged.
- Original upstream: https://github.com/Zihao-Felix-Zhou/UavNetSim commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed, source v2.0.0 requires Python >=3.11. UavNetSim-v1 paper arXiv2507.09852 is NOT a proof of v2/ Warp full parity.
- Vast RTX3060 12GiB driver595.104.02; project isolated Python3.10.22 torch2.7.1+cu118 Warp1.18.0 SimPy4.1.2, pip install -r requirements.txt and pip check PASS. Upstream full original scene/Simulator uses separate Python3.12 environment. uv pip install without index strategy failed first-index setuptools resolution, while Python pip succeeded.

## Actual result gates, all raw logs bundled
| Gate | Actual result / evidence |
|---|---|
| Project tests/ subset | 927 passed,6 skipped,125 subtests. evidence/v170_full_pytest.log |
| Full repo pytest | 1054 passed,7 skipped,207 subtests,0 failed,182.26 sec. evidence/v170_full_repository_pytest.log |
| Original source manifests/policy before V170 | 709 root SHA,144 research SHA,711 tracked files and zero violations |
| Frozen V157 GPU Warp E4096,H1000 gentle patrol | PASS 4,096,000 world-step calls,53.067s,~77,185 worldsteps/s; safety=0,overflow=0,nonfinite=0,reward ledger error=0. evidence/gpu/e4096_h1000_gentle_patrol.json |
| CUDA adverse E1024,H1000 modes | boundary_push PASS,command_churn PASS,random_exploration PASS. evidence/gpu/ mode names .json .log |
| Real MATD3 and MASAC optimizer | PASS 2 critic updates+actor/target changes per algorithm,4 heldout episodes on non-default CUDA stream per algorithm. evidence/gpu/matd3_masac_optimizer_smoke.json |
| Official V157 launcher 2000 episodes, H1000, both | DRY-RUN PASS, no actual 2000 episode training. evidence/gpu/v157_launch_dry_run.json |
| Actual original UavNetSim real SimPy | 4 packet probes,2 TTL node-count controls,3 full original Simulator3UAV x2sec seeds44/45/46 PASS,9 original JSON. evidence/original_simpy/ |
| Original vs Warp controlled packet comparison | 3/3 timestamps 50us DATA /372us ACK start /492us ACK complete matched. evidence/v170_original_warp_matched_delta.json |

WARNING: 4,096,000 is world-step calls and may include done-world no-ops, not unique RL learner transitions. torch_peak_vram_mib=0 is Torch allocator only; not total GPU memory allocated by Warp. The short optimizer smoke does NOT demonstrate convergence, nor is heldout4 statistically conclusive. Real multi-seed training, scientific calibration remain OPEN.

## Newly diagnosed 40us false parity conflict — negative and positive evidence
Invoking original upstream probe with --seed 44 forced CSMA random backoff40us against saved Warp fixture0us: original DATA90/ACK412/complete532us vs Warp 50/372/492. The comparator correctly raised AssertionError (evidence/v170_original_vs_warp_comparison.log), not a MAC implementation bug. Original probe already chooses a matched initial-backoff seed automatically if --seed OMITTED: seed26 for single/ACK-loss, seed1584 for collision. Running matched-upstream packet probe without --seed gave exact 50/372/492 timing and comparison PASS (evidence/original_simpy_matched plus v170_original_warp_matched_delta.json).

V170 adds scripts/gpu/v170_original_uavnetsim_matched_parity_gate.py to enforce upstream commit and clean tracked code, never manually override matched-backoff seed, refuse output inside source trees, validate matched timestamps and explicitly refuse claiming full mission parity. tests/test_v170_original_uavnetsim_backoff_repro.py verifies those invariants.

## Original source vs current scenario: do not claim full equivalence
Original SimPy MAC randint(0,CW-1) vs Warp default [0,CW]; original DATA 1024B plus headers464bits =4328us at2Mbps vs compact Warp DS frame312us; original SINR per-packet capture vs Warp first-lock (optional V165 same-slot strongest capture not general partial-overlap); original retries increment TTL vs Warp hop TTL separate; queue original200 vs Warp64; Greedy/DSDV vs GCS HELLO/DV; original full Simulator scene 600×600m,3UAV, A2A LoS, while frozen V157 1000×1000m,6UAV,15 static targets. Online SionnaRT was NOT exercised. Isolated matched-input packet-event parity PASS; full protocol PHY/MAC statistical/bit-exact parity NOT PROVEN.

## What the frozen scenario contains and what still requires research
| Component | Frozen behavior | Scientific limitation |
|---|---|---|
| Geometry, UAV | synthetic 1000m square,5 buildings,6 UAV altitude50m, vmax15m/s, accel5m/s², horizon1000 dt1s | no DEM/field maps,wind or corridor OOD |
| Sensor/targets | 15 fixed targets, range50m, Pd=.85 Pf=.03, occlusion | no measured ROC/moving targets |
| DS | 20x20, raw_u16_count, vacuous prior, AoI eta0 | temporal/spatial correlation may produce overconfidence; need ECE/Brier and discounting |
| Action | exactly two learned XY continuous actions | PEER semantic dissemination OFF, GCS HELLO/DV routing ON; no learned relay/TX |
| RF/MAC | TX fixed0.1W, CCA−82dBm, noise4.389577e−13W, 12dB/building NLoS, seven-state DCF surrogate, channel dt1s | uncalibrated RF, frame timing, network congestion and 1s quasi-static approximation |
| Energy/reward | initial180kJ, lambda_b0, first_visit/confirm/GCS delivery and penalties | calibrated propulsion/PA not proven; local exploration != delivered coverage |
| Safety | 50m clearance,66 action candidates+backup | no continuous-time formal safety theorem |
| Replay/training | E1024,B2048,R500k CPU, actor encoded553, critic3318, MATD3/MASAC | replay500k/1024≈488 vector ticks < horizon1000; multiseed convergence and phase bias open |

Primary code: research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml; research/zhang_xue/src/zhang_xue/gpu/mission_v79.py,mission_v80.py,kernels/; scripts/gpu/v157_launch.py,run_v151_episode_rollout.py,v161_training_path_smoke.py; uav_network/algorithms/baselines/.

## Peer-reviewed Q1 foundations and what they do NOT prove
- Zhang/Lin/Zhu et al., 2024 IEEE Transactions on Intelligent Vehicles (SJR2025 Automotive Engineering Q1), DOI 10.1109/TIV.2024.3352581: DS belief map and uncertainty. Does not establish UavNetSim Warp packet fidelity.
- Fei/Bao/Zhu et al., 2022 IEEE Internet of Things Journal (SJR2025 Q1), DOI 10.1109/JIOT.2022.3165278: cooperative search under limited communication. Does not justify exact RF constants.
- Liao/Wang/Shi et al., 2023 Aerospace Science and Technology 142:108605 (SJR2025 Q1): improved DS evidence fusion and situational awareness. Correlated evidence not calibrated here.
- Zeng/Xu/Zhang, IEEE Transactions on Wireless Communications 2019 DOI 10.1109/TWC.2019.2902559: propulsion-power analytical model, not field measurement.
- Zhou et al. arXiv:2507.09852: original UavNetSim-v1, not Q1 journal; v2 original source must be separately audited.
- Electronics2026 AoI-and-DS cooperative search https://www.mdpi.com/2079-9292/15/9/1875: directly relevant prior art, assess novelty carefully.
- CORE A* is conference grade, NOT a synonym for journal quartile Q1; cite year and category.

## Step-by-step reproducibility on a new Vast
1. Clone V170 source branch; create project Python3.10 and install requirements exactly using Python pip.
    git clone -b experiment/v170-upstream-final-reverification-20261130 https://github.com/truongdaoanhduy/uav_network.git
    cd uav_network
    uv python install 3.10
    uv venv --python 3.10 .venv
    .venv/bin/python -m ensurepip --upgrade
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip check
2. Run manifests, policy, and full repository test.
    .venv/bin/python scripts/maintenance/verify_source_manifests.py --check
    .venv/bin/python scripts/maintenance/check_project_policy.py --scope full
    .venv/bin/python -m pytest -q
3. Clone original upstream and compare only matched isolated packets (script selects correct RNG).
    git clone https://github.com/Zihao-Felix-Zhou/UavNetSim.git ../upstream_UavNetSim
    git -C ../upstream_UavNetSim checkout c2703f24eb58cdb557a5f67ded5c7b0368a964ed
    .venv/bin/python scripts/gpu/v170_original_uavnetsim_matched_parity_gate.py --upstream ../upstream_UavNetSim --output-dir ../v170_packet_parity
4. Test CUDA world and learner without full training.
    S=research/zhang_xue/configs/scenario_v157_ds_only_1km_step1000.yaml
    P=.venv/bin/python
    $P scripts/gpu/v98_warp_4096x900_endurance_gate.py --scenario "$S" --envs 4096 --steps 1000 --device cuda:0 --seed 46 --motion gentle_patrol --output /tmp/gpu.json
    $P scripts/gpu/v161_training_path_smoke.py --output /tmp/learner.json --envs 16 --eval-episodes 4 --seed 44 --device cuda:0
    $P scripts/gpu/v157_launch.py --algorithm both --episodes 2000 --steps 1000 --seed 44 --offline-ok
5. For full original upstream Simulator use separate Python>=3.11 venv + original dependencies, compile original default_scene via main.py compile-scene ... --no-osm2world, then scripts/gpu/v163_original_full_simpy_a2a_trace.py seed44/45/46. NOT a matched-scale V157 mission.
6. Only after planning compute and heldout may users explicitly use launcher --execute. Actual 2000ep pilot and multi-seed learning not included here.

## Historical root causes and 54-item register
The original V168 independent audit is appended verbatim below. Its results are HISTORICAL and MUST NOT be misreported as this new Vast test. Source changes from V166 through V168 and full 54 entries are preserved in the release archive.

---
# V168 — Báo cáo cuối kiểm toán kịch bản UAV, lỗi và xung đột (30/11/2026)

## 1. Phạm vi và nguyên tắc chốt

Source kiểm toán: GitHub truongdaoanhduy/uav_network, nhánh experiment/v168-independent-v167-conflict-audit-20261130, commit f6d400cb4ddbf55ded4301f3dc8cac9a8f9a9a81.

Kịch bản và learner đã khóa 6/6 SHA-256, tag scenario-v157-v160-frozen-20261129, commit 2becd5ebfc2b7804abf0c6807faf22cdd0f2600f, không sửa YAML, canonical, V147/V149, per-coordinate Adam hoặc config learner. Kịch bản: bản đồ 1km x 1km, 6 UAV fixed altitude 50m, 15 mục tiêu tĩnh, DS belief20x20, 1 GCS cố định, 1000 bước 1 giây, hai action học XY, network fixed PHY/MAC surrogate, PEER semantic OFF và TX fixed0.1W.

V168 không tuyên bố đã chứng minh không tồn tại bug trong mọi trạng thái, không chứng minh UavNetSim bit/event-exact, chưa hiệu chuẩn thực địa hay chứng minh safety hình thức. GO ở đây chỉ là nghiệm thu kỹ thuật có phạm vi để bắt đầu Pilot, không phải nghiệm thu toàn bộ kết luận khoa học.

## 2. Phân biệt 54 mục trong hồ sơ

Sổ V168_54_ISSUE_REGISTER_DETAILED_VI.md ghi 54 dòng mục cùng RootCause, Impact, Resolution, Evidence, file hash và dòng nguồn: 45 mục lịch sử V166 (nhiều mục là giả định nghiên cứu, không phải bug), 6 lỗi N001–N006 từ V167, 3 lỗi bổ sung N007–N009 từ V168. Một số mục V166/C001–C003 bị N001 và N003 mở rộng; không được báo là 54 lỗi còn tồn tại.

## 3. Sáu phát hiện V167 và kiểm chứng độc lập

N001 P1 — thiếu fail-closed type/range cho max_events, seed, flag bool, dt_s và tổ hợp peer/mule. V167 bổ sung kiểm tra; V168 bổ sung ranh giới seed/float32 bên dưới.

N002 P1 — heldout eval không kiểm tra Warp sticky packet-event overflow khi world.step() chạy với host guard false. V167 thêm kiểm tra world.network.data. V168 thử thực trên RTX3060: cố tình đánh overflow=1 sau một bước Warp thật, evaluator raise RuntimeError ngay step1, active_overflow_worlds=1. Log và JSON ở evidence/gpu/from_vast.

N003 P1 — launcher V157 chỉ ghim hash bốn tệp, bỏ sót V149 per-coordinate Adam và learner YAML; launcher V151 thiếu MATD3 inactive mask. V167 pin đủ sáu, V168 xác minh exact SHA6/6 và cả hai thuật toán dry-run 2000 episodes đúng scenario/horizon/mask.

N004 P1 — khởi tạo Warp world trong train chưa nằm trong current Torch CUDA stream. V167 dùng wp.ScopedStream; V168 giữ nguyên semantics khi rút ngắn 500-line runner. V161 actual RTX3060 smoke test cả hai thuật toán kèm heldout nondefault stream PASS.

N005 P2 — CLI báo sai tên --eval-interval, dry-run tạo thư mục và đòi disk5GiB dù không train. V167 sửa; V168 dry-run không tạo thư mục, không bị preflight false alarm.

N006 P2 — training Warp world vẫn giữ VRAM khi final 1000-env heldout tạo world mới; test V165 thiếu importorskip Warp. V167 giải phóng trước heldout; V168 GPU smoke và test riêng PASS. Chưa đo trực tiếp mức VRAM tiết kiệm tại 1024env +1000eval, chỉ xác nhận thứ tự code và đường chạy nhỏ hoạt động.

## 4. Ba lỗi V167 bị bỏ sót, tái hiện rồi vá trong V168

N007 P1 — SEED ALIAS / RF BOUNDARY. V167 chấp nhận seed bất kỳ >=0. Warp kernel dùng signed32, seed=0 và 2**32 tạo cùng hash khởi tạo, seed=1 và 2**32+1 trùng nhau. V167 đồng thời chấp nhận finite dB=1e308, nhưng chuyển đổi sang linear bằng pow gây OverflowError khi world init. N007 mới FAIL8 PASS7 trước sửa; sau sửa PASS15. V168 chặn seed ngoài 0..2147483647 và dB không biểu diễn được dưới dạng finite normal float32. Seed44 và các hằng PHY frozen không thay đổi.

N008 P2 — POLICY SOURCE. V167 tăng run_v151_episode_rollout.py từ dưới 500 lên 513 dòng; 2 bài test kiến trúc repo FAIL. V168 trích guard ra v168_overflow_guard.py và viết gọn phần dùng CUDA stream, giữ runner đúng 500 dòng. Không bỏ chức năng kiểm tra overflow; đúng AST regression V167.

N009 P1 — SOURCE INTEGRITY. V167 thay 9 file nhưng chưa cập nhật SOURCE_SHA256_MANIFEST.json, khiến 2 bài full-suite fail. V168 stage đúng mọi source, tạo lại root707 và research144 manifest, policy709 source files với 0 vi phạm; cold unzip test sẽ xác thực thêm.

Test chính thức trên V167 source sau patch gốc: 1004 PASS, 4 FAIL, 34 SKIP, 203 subtests. Trên V168: full pytest hai lượt độc lập, mỗi lượt 1023 PASS, 0 FAIL, 34 SKIP, 203 subtests; 71 target regression PASS. 34 skip không được coi là PASS.

## 5. Bản đồ, sensing, DS và reward còn giới hạn gì?

Bản đồ tổng hợp 1km² và geometry 5 tòa nhà tròn của kịch bản chuẩn; target tĩnh, 15 mục tiêu; không mô phỏng gió, terrain/DEM phức tạp hay chuyển động nạn nhân. Camera FOV radius50m với Pd0.85/Pf0.03 và vật cản hình trụ chưa là ROC cảm biến thực.

DS raw_u16_count tích lũy evidence ở cùng cell từng giây; nếu quan sát liên tiếp tương quan thì confidence có thể quá tự tin. Dữ liệu của 6 UAV cũng có thể tương quan khi cùng nhìn một cell. Đây là khoảng trống kiểm định độ tin cậy ECE/Brier/FDR, không phải bằng chứng code crash. Ablation đề xuất: cooldown/temporal discount trong cùng UAV, cautious/dependence discount giữa UAV, reliability diagram, calibrate Pd/Pf. Thực hiện sau Pilot và trên branch scenario khác; baseline V157 frozen giữ nguyên.

Reward khám phá first-visit trong thế giới không bằng GCS-delivered coverage. TP-ever latch reward và TP-active terminal khác nhau khi confidence đổi; false-positive penalty first-ever và hold penalty cần giải thích. Lambda energy explicit bằng 0 nhưng pin vẫn tiêu thụ; không được gọi là tối ưu TX power theo RL.

## 6. UavNetSim-v2 gốc và mạng Warp: những khác biệt phải ghi trong paper

Mã gốc thực thi từ Zihao-Felix-Zhou/UavNetSim Git commit c2703f24eb58cdb557a5f67ded5c7b0368a964ed, pyproject version2.0.0, SimPy4.1.1. V168 chạy lại 4 actual original packet-event cases (single_1024/single_312/collision_312/ack_loss_312), 2 node-count TTL controls, và ba full original Simulator 3UAV x2second seeds44/45/46, tổng9 exit0. Raw JSON/log nằm evidence/upstream.

Khác biệt cố ý và thực tế:
- Upstream DATA 1024B + lower headers 464bits ->8656bits/2Mbps =4328us; Warp DS compact 280+32us per semantic entry, không thể so PDR/airtime trực tiếp như cùng bitrate+payload.
- Original upstream Channel _evaluate() per-packet SINR/capture, Warp first RX lock khi capture OFF; V165 opt-in strongest same-slot capture ON không hỗ trợ mọi partial overlap/late preamble.
- Original SimPy CSMA_CA randint(0,CW-1) so với Warp default 0..CW; queue upstream200 so với Warp64, route Greedy/DSDV upstream khác HELLO/DV to GCS.
- Original UavNetSim tăng ttl tại mỗi MAC unicast attempt; receiver drop theo n_drones+1. Warp tách HopTTL khỏi retries có cơ sở semantic, nhưng không phải parity original.
- A2A upstream LoS free_space pathloss exponent2 và urban NLoS exponent3 plus12dB; Warp có binary_nlos/multi_obstacle/rf_opaque hình trụ tổng hợp. Formula có phần tương tự không đồng nghĩa cả channel/protocol 100% giống original. Sionna RT tùy chọn upstream không chạy trong 3-node A2A validation.
- Runtime Warp MAC network step duration1e6us trước update UAV motion và refresh gain. Link trong một tick quasi-static, ở vmax15m/s có thể ảnh hưởng packet delivery; ablation 0.25/0.5/1.0sec cần branch mới.
- MAC và PHY trong Warp được gọi là parameterized 7-state IEEE 802.11b DCF surrogate, KHÔNG phải bản port hoàn chỉnh UavNetSim-v2 hay chứng nhận IEEE conformance.

## 7. Safety shield, power và chuẩn trích dẫn

Shield 66 candidate, safe distance50m, dt1sec, vmax15m/s, accel5m/s², finite backup; empirical fail-closed safety, không có formal continuous-time control barrier function theorem. V168 3 stress CUDA: boundary_push, command_churn, random_exploration, mỗi 1024env x1000step, tất cả 0 safety failure,0 Warp overflow,0 nonfinite, reward ledger error <2e-6. Đây là kiểm tra finite benchmark, không bảo đảm mọi corridor hay dynamic disturbance.

Mô hình propulsion rotary wing tham khảo Yong Zeng, Jie Xu, Rui Zhang (IEEE TWC2019), không phải thử nghiệm đo pin thật. Tham số pin, PA và RX circuitry surrogate cần sensitivity. UavNetSim gốc energy defaults khác kịch bản; không buộc Warp sao chép nếu mục tiêu không phải bit-exact original. Hướng reviewer Q1: diễn giải research gap từ prior literature, ablation khoa học, không tự gán CORE A* cho journal, cần năm/quartile/ngành phù hợp.

Nguồn: original code https://github.com/Zihao-Felix-Zhou/UavNetSim ; IEEE TWC2019 https://doi.org/10.1109/TWC.2019.2902559 ; CSMA/CA capture https://arxiv.org/abs/0710.5242 ; UavNetSim-v1 https://arxiv.org/abs/2507.09852 ; DS & AoI Electronics2026 https://www.mdpi.com/2079-9292/15/9/1875 ; Zhang IEEE T-IV https://ieeexplore.ieee.org/document/10388472 .

## 8. Warp parallel MARL — chuẩn bị Pilot và vấn đề cần giám sát

RTX3060 Vast host31GiB RAM/VRAM12GiB dùng được với V157 frozen. Replay 500000 transitions CPU FP32 khoảng12.409GiB; local Ubuntu chỉ ~7.5GiB không đủ. E1024/R500K = 488.28125 vector steps trong FIFO, thấp hơn horizon1000, không phải code bug; có rủi ro replay phase skew/critic overfit.

MATD3 và MASAC CUDA thật mỗi algorithm2 critic updates và4 deterministic heldout episodes PASS; chưa chứng minh convergence hay policy cải thiện. Nên Pilot V157 frozen E1024/R500K seed44 cả hai, log critic loss, actor saturation, pre-tanh, MASAC alpha, reward ledger, active safety, coverage vs GCS-delivery, PDR/AoI, replay phase. Sau Pilot mới quyết định ablation E512/R512K hoặc 1M hay thay đổi LayerNorm/UTD trên nhánh độc lập.

V168 E4096x1000 gentle patrol frozen seed46 PASS 51.628s; 0 safety, overflow, NaN, ledger difference, mọi trường JSON ngoài elapsed_sec và world_steps_per_sec KHỚP tuyệt đối V166 trước sửa. Lệnh V157 dry-run cả MATD3/MASAC episodes2000 H1000 seed44 không tạo runs_dir, chọn đúng masked learner và 6 SHA. Pilot 2000 episodes và multiseed chưa thực thi trong gói này.

## 9. Các bước nghiệm thu

Bước 1: Pin version source commit f6d400..., tag frozen và 6 SHA. Bước 2: full pytest và source manifest check, project policy. Bước 3: ba CUDA adverse controls và E4096 endurance seed46. Bước 4: thử CUDA live overflow fault injection và MATD3/MASAC smoke. Bước 5: đối chiếu original SimPy source/payload/capture/TTL, không claim parity đầy đủ. Bước 6: cold extract ZIP không có Git và lặp full suite. Bước 7: bắt đầu Pilot trên branch training riêng.

Phán quyết: ENGINEERING GO cho frozen 2-action XY baseline với bằng chứng giới hạn rõ ràng. SCIENTIFIC OPEN cho calibration, independent DS, radio packet fidelity, formal shield, OOD map và long-horizon multi-seed learning. Không khẳng định mã không còn bất kỳ bug nào trong thế giới chưa thử.
