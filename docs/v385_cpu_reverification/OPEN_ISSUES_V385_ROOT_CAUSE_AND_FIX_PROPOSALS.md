# V385 — các nguyên nhân/biện pháp trong V382 chưa được đóng với bằng chứng CPU

Nguồn: `116_ISSUE_V384_INPUT.csv` + `V382_DEEP_AUDIT_ROOT_CAUSES_AND_FIXES_20261210.zip`. **Trích đoạn V382 là đề xuất, không phải kết quả thử V385**.
V385: {'FIX_REPRODUCED_CPU': 58, 'PARTIAL_OR_CONTESTED': 33, 'NOT_INDEPENDENTLY_VERIFIED': 24, 'ALLEGATION_REFUTED_BY_CPU': 1}; còn mở = 57. Phân loại chính xác nằm trong CSV.

Không được ngầm coi người báo cáo đúng: tiêu đề là cáo buộc kiểm toán, chưa phải phản ví dụ tái hiện trên code mới.

## V382-V1-C04 — Mâu thuẫn hợp đồng schema giữa 2 parser V380 Neighbor82 (`v380_neighbor82_schema.py` vs `train_localobs_v376.py`) và thiếu cờ CLI `--prune-fixed-power-obs-v376

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** scripts/gpu/v380_neighbor82_schema.py:84-87`; `scripts/gpu/train_localobs_v376.py:19-27, 51-62, 65-76`; `scripts/gpu/train_one_hop_power_v365.py:538-611.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Mâu thuẫn hợp đồng schema giữa 2 parser V380 Neighbor82 (`v380_neighbor82_schema.py` vs `train_localobs_v376.py`) và thiếu cờ CLI `--prune-fixed-power-obs-v376.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: ```diff --- a/scripts/gpu/train_localobs_v376.py +++ b/scripts/gpu/train_localobs_v376.py @@ -14,27 +14,31 @@ from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365 from scripts.gpu.local_power_obs_v376 import actor_obs_dim_v376 from scripts.gpu.compare_rf100_learner_v375 import verify_100mw_run_v375 +from scripts.gpu.warmup_units_v380 import resolve_learning_starts_v380, validate_update_feasibility_v380 SCHEMA="V376_LOCAL_RADIO_MODE_100MW_V1" NEIGHBOR82_SCHEMA="V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1" REQUIRED={ 'schema','enabled','power_mode','hello_frame_bytes', 'actor_obs_mode','actor_obs_dim','max_learned_power_w', 'ack_power_w','gcs_hello_power_w','prune_fixed_power_obs_v376', 'envs','steps','seed','batch_size','learning_starts','updates_per_step', 'max_events_per_step' } -MODES=("fixed_both_learn_route","learned_both") +MODES_V376=("fixed_both_learn_route","learned_both") +MODES_V380=("fixed_both_learn_route","fixed_hello_learn_data","learned_both") def parse_v376_localo.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C05 — Sửa chữa D2-C20 chưa đầy đủ: `gradient_norm_and_clip` với `UAV_FAST_GRAD_CLIP=1` vẫn trả về CPU tensor cho actor gradient rỗng trên CUDA

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** uav_network/algorithms/core/precision.py:64-74, 135-141`; `uav_network/algorithms/core/optimization.py:27-33, 42, 48, 107-109.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Sửa chữa D2-C20 chưa đầy đủ: `gradient_norm_and_clip` với `UAV_FAST_GRAD_CLIP=1` vẫn trả về CPU tensor cho actor gradient rỗng trên CUDA.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: [code diff in original V382 ZIP] - **Test hồi quy (pytest)**: [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C08 — Phản biện quyết định bác bỏ `D2-C17`: bác bỏ ép `0.0` là đúng về PHY/MAC, nhưng còn mâu thuẫn kiến trúc với `canonical_continuous`, ô nhiễm `prior_data`/`mean_p_data_w`, và lỗi UAV chết `0.0 -> 262.5 mW` trong replay

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** uav_network/algorithms/baselines/hybrid_matd3_v344.py:162-163, 221, 267, 286-288`; `uav_network/algorithms/core/action_utils.py:19-25`; `scripts/gpu/train_one_hop_power_v365.py:243-256, 303, 383`; `tests/test_v382_step15.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Phản biện quyết định bác bỏ `D2-C17`: bác bỏ ép `0.0` là đúng về PHY/MAC, nhưng còn mâu thuẫn kiến trúc với `canonical_continuous`, ô nhiễm `prior_data`/`mean_p_data_w`, và lỗi UAV chết `0.0 -> 262.5 mW` trong replay.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: [code diff in original V382 ZIP] [code diff in original V382 ZIP] > Áp dụng `_mask_inactive_continuous` thay thế toàn bộ phép nhân `continuous * active[..., None]` tại `act()`, `_target_actions()`, `update()`, `_validated()` và bước sinh hành động warmup trong `scripts/gpu/hybrid_matd3_v344.py`. ```diff --- a/scripts/gpu/train_one_hop_power_v365.py +++ b/scripts/gpu/train_one_hop_power_v365.py @@ -296,6 +296,15 @@ + # Tách riêng setting vs actual DATA TX power (chỉ tính khi thực sự có phát DATA) + tx_data_mask = (step_data_airtime_us > 0) + if tx_data_mask.any(): + actual_data.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C09 — Sửa chữa D1-C02 (`warmup_units_v380.py`) chưa chặn `batch_size > min(4096, envs * steps)`, thiếu metadata warmup ở `v338`/`v345`, và bỏ sót 6 script anh em

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** scripts/gpu/train_one_hop_power_v365.py:124-127, 348-353`; `scripts/gpu/v380_neighbor82_schema.py:52-60`; `scripts/gpu/hello_data_experiment_v338.py:196-199, 251-260`; `scripts/gpu/train_joint_radio_v345.py:75-78, 198-24.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** V345 missing impossible-batch preflight; source V380 already had warmup units.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: [code diff in original V382 ZIP] > Gọi `validate_update_feasibility_v380(...)` sau khi resolve warmup trong `train_one_hop_power_v365.py`, `v380_neighbor82_schema.py`, `train_localobs_v376.py`, `train_hello_power_v338.py`, `train_data_power_v345.py`. Đồng thời tại `train_hello_power_v338.py` và `train_data_power_v345.py`, bổ sung 3 khóa metadata `warmup_unit`, `learning_starts_transitions`, `learning_starts_vector_steps` vào `result`, và chuẩn hóa 6 script vệ tinh (`compare_neighbor82_power_v377.py` cùng các script so sánh/chạy thử liên quan) truyền tường minh `learning_starts_transitions`. - **Test hồi quy (pytest)**: ```python def test_v382_v1_c09_update_feasibility_rejects_oversized_batch_and_warmup(): import pytest from scri.
- **Đã áp dụng hay không:** V345 preflight rejects batch_size > min(4096, envs*steps), but V338 and satellite launchers metadata/input constraints are still not audited.
- **Bằng chứng hoặc phép thử còn thiếu:** tests/test_v385_wave1_red.py::test_v1_c09_joint_pilot_rejects_impossible_batch_before_world_creation.
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C10 — Bộ 3 cấu hình `configs/v380_neighbor82_*.json` là smoke-test (`envs=2, steps=8`, `enabled: true`) thiếu nhãn, thiếu arm `fixed_100mw`/JSON cho `train_localobs_v376.py`, và `run_one_hop_cpu_v365` chấp nhận `bool` cho `envs`/`steps

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** configs/v380_neighbor82_fixed_both_actor88.json:3-9`; `configs/v380_neighbor82_fixed_hello_actor89.json:3-9`; `configs/v380_neighbor82_learned_actor90.json:3-9`; `scripts/gpu/train_one_hop_power_v365.py:119.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Bộ 3 cấu hình `configs/v380_neighbor82_*.json` là smoke-test (`envs=2, steps=8`, `enabled: true`) thiếu nhãn, thiếu arm `fixed_100mw`/JSON cho `train_localobs_v376.py`, và `run_one_hop_cpu_v365` chấp nhận `bool` cho `envs`/`steps.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: [code diff in original V382 ZIP] [code diff in original V382 ZIP] > Cập nhật `"profile_tier": "smoke"` trong cả 3 file hiện có (`configs/v380_neighbor82_learned_actor90.json`, `configs/v380_neighbor82_fixed_hello_actor89.json`, `configs/v380_neighbor82_fixed_both_actor88.json`) và tạo mới `configs/v380_neighbor82_fixed100mw_baseline.json` (`power_mode: "fixed_100mw"`, `updates_per_step: 0`, `profile_tier: "smoke"`) cùng `configs/v380_neighbor82_localobs_fixed_actor88.json` (`schema: "V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1"`, `profile_tier: "smoke"`). - **Test hồi quy (pytest)**: ```python def test_v382_v1_c10_rejects_bool_envs_steps_and_enforces_profile_tier(): import pytest from scripts.gpu.train_one_hop_power_v365 import run_one_hop_cpu_v365 with pytest.raises(ValueError, match="strict int"): run_one_hop_cpu_v365(envs=Tru.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C11 — Nhiều test mới trong bộ 15 file `tests/test_v38*.py` quá nông hoặc mock bỏ qua đúng đường thực thi có lỗi

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; SHARED_CORE, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** tests/test_v381_d3_c01_gcs_request_accounting.py:10,30`; `tests/test_v382_step09_d3_c03_frame_rf_source.py:8-29`; `tests/test_v382_step13_d2_c25_fp16_logstd.py:16-30`; `tests/test_v382_step14_d2_c20_empty_gradient_device.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Nhiều test mới trong bộ 15 file `tests/test_v38*.py` quá nông hoặc mock bỏ qua đúng đường thực thi có lỗi.
- **Phương án ghi trong ZIP V382 (True):** ### [V1-C11] (P2) Nâng cấp 7 bộ test nông trong `tests/test_v38*.py` thành test hồi quy thực chất - **So sánh Fix A vs. Fix B**: - Cả A và B hoàn toàn nhất trí danh sách 7 file test nông cần gia cố ngay sau khi hoàn tất các bản vá Wave 0–2 để loại bỏ mock/source-grep và thay bằng kiểm chứng thực thi thật: 1. `tests/test_v381_d3_c01_ack_power_regression.py` (tương ứng `V1-C01`/`V1-C02`): bổ sung tích hợp MAC/PHY cho legacy `tx_power=0.5` giữ ACK `0.5 W` và `PKT_E2E_ACK` khi `data_power_control=0`. 2. `tests/test_v382_step09_gradient_clip_device.py` (`V1-C05`): chạy thật trên cả `UAV_FAST_GRAD_CLIP=0/1` và 3 mode `global`/`per_parameter`/`none` khi toàn bộ `.grad is None`. 3. `tests/test_v382_step13_fp16_log_softmax.py` (`V1-C06`): kiểm tra trực tiếp `masked_log_probabilities` và `VanillaStochasticHybridActor` với tensor FP16 cực biên (`60000.0`) ở cả `deterministic=True/False`. 4. `tests/test_v382_step14_critic_bn_vectorize_guard.py` (`V1-C07`): khởi tạo thật `MASACLearner` với `critic_batch_norm=True` xác nhận tồn tại `nn.BatchNorm1d`.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V1-C14 — Kiểm tra xung đột cờ CLI trong `train_one_hop_power_v365.py` (D1-C01) cắt chuỗi thô trên `sys.argv` và còn trùng khóa từ điển trong `result

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức LOW.
- **Vị trí mã nguồn báo cáo:** scripts/gpu/train_one_hop_power_v365.py:409, 420-421, 582-586.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Kiểm tra xung đột cờ CLI trong `train_one_hop_power_v365.py` (D1-C01) cắt chuỗi thô trên `sys.argv` và còn trùng khóa từ điển trong `result.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (V382 Unified Diff)**: ```diff --- a/scripts/gpu/train_one_hop_power_v365.py +++ b/scripts/gpu/train_one_hop_power_v365.py @@ -417,8 +417,6 @@ 'actor_obs_base_dim':actor_obs_base_dim, 'prune_fixed_power_obs_v376':prune_fixed_power_obs_v376, 'pruned_obs_dim_count':actor_obs_base_dim-actor_obs_dim, - 'fixed_hello_power_w':fixed_h, - 'fixed_data_power_w':fixed_d, 'max_learned_power_w':float(max_learned_power_w), @@ -538,54 +536,63 @@ def main(): + _SCIENTIFIC_DEFAULTS = { + 'envs': 8, 'steps': 12, 'seed': 44, 'batch': 16, + 'learning_starts': None, 'learning_starts_transitions': None, + 'updates_per_step': 1, 'power_mode': 'learned_both', + 'fixed_hello_w_override': None, 'max_events_per_step': None, + 'gcs_hello_power_w': 0.1, 'ack_power_w': 0.1, 'max_learned_power_w': 0.1, + 'hello_frame_bytes': 110, 'neighbor82_v377': False, + 'prune_fixed_power_obs_v376': False, 'peer_observation_mode': 'auto', + 'actor_obs_mode': 'full95', + } p=argparse.ArgumentParser(allow_abbrev=False) - p.add_argument('--envs',type=int,default=.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C04 — Các khiếm khuyết về độ ổn định, khám phá và kiểm soát ràng buộc trong `HybridMATD3V344` & `train_one_hop_power_v365.py

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `uav_network/algorithms/baselines/hybrid_matd3_v344.py:83, 85, 144, 189-209, 222-225, 246, 270, 288-294, 314-318.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Các khiếm khuyết về độ ổn định, khám phá và kiểm soát ràng buộc trong `HybridMATD3V344` & `train_one_hop_power_v365.py.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) ```diff --- a/uav_network/algorithms/baselines/hybrid_matd3_v344.py +++ b/uav_network/algorithms/baselines/hybrid_matd3_v344.py @@ -80,12 +80,17 @@ class HybridMATD3V344: self.gamma=.99;self.tau=.005;self.policy_delay=2 self.target_noise=.2;self.target_noise_clip=.5;self.gumbel_tau=1. + self.gumbel_tau_start=1.0;self.gumbel_tau_end=1.0;self.gumbel_tau_anneal_updates=0 self.updates=0 - torch.manual_seed(seed) - self.actors=nn.ModuleList([_mlp(obs_dim,self.actor_policy_cont_dim+D) for _ in range(N)]).to(self.device) - q_in=N*(obs_dim+CONT+D) - self.critic1=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device) - self.critic2=nn.ModuleList([_mlp(q_in,1) for _ in range(N)]).to(self.device) + with torch.random.fork_rng(devices=[self.device] if self.device.type=='cuda' else []): + torch.manual_seed(seed) + self.actors=nn.ModuleList([_mlp(obs_dim,self.actor_policy_cont_dim+D) for _ in range(N)]).to(self.device) + q_in=N*(obs_dim+CONT+D) + self.critic1=nn.ModuleList([_mlp(q_in,1) f.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C05 — Trùng khóa JSON (`fixed_hello_power_w`, `fixed_data_power_w`), thiếu đo lường theo episode/held-out eval, và giả định `dt_s == 1.0` trong `active_uav_seconds

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** scripts/gpu/train_one_hop_power_v365.py:167-180, 302, 376-383, 409, 420-421.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Trùng khóa JSON (`fixed_hello_power_w`, `fixed_data_power_w`), thiếu đo lường theo episode/held-out eval, và giả định `dt_s == 1.0` trong `active_uav_seconds.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] ### 3. Kiểm thử hồi quy (`pytest`) [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C08 — MASAC`: `log_alpha` không được kẹp biên, rollback bằng `torch.where` sau `alpha_step` làm sai lệch Adam moments, và bất đối xứng entropy giữa shared vs unshared critic

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** uav_network/algorithms/masac/learner.py:279-293, 404, 416-429.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** MASAC`: `log_alpha` không được kẹp biên, rollback bằng `torch.where` sau `alpha_step` làm sai lệch Adam moments, và bất đối xứng entropy giữa shared vs unshared critic.
- **Phương án ghi trong ZIP V382 (True):** **Hợp nhất toán học của A + snapshot Adam moments của B + clamp `[-10.0, 5.0]`**. ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) ```diff --- a/uav_network/algorithms/masac/learner.py +++ b/uav_network/algorithms/masac/learner.py @@ -285,10 +285,12 @@ class MASAC(nn.Module): else: targets = [] qs = (self._expected_q_all(self.target_critics, data["next_state"], joint, continuous) if vectorized else None) + team_entropy = -(alpha_d[None, :] * (probs * log_probs).sum(-1) + + alpha_c[None, :] * logs).sum(-1) for i, critic in enumerate(self.target_critics): q = (qs[:, i] if vectorized else self._expected_q(critic, data["next_state"], joint, continuous[:, i], i)) - soft = (probs[:, i] * (q - alpha_d[i] * log_probs[:, i])).sum(-1) - alpha_c[i] * logs[:, i] + soft = (probs[:, i] * q).sum(-1) + team_entropy targets.append(soft_bellman_target(data["reward"], data["terminated"], soft, a.gamma)) target = torch.stack(targets, 1) @@ -403,27 +405,45 @@ class MASAC(nn.Module): hc, hd, tc, td = (torch.stack(v) for v in (entropies_c, entropies_d, .
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C11 — Tập hợp lỗi cấu trúc và số học nghiêm trọng trong `VanillaMATD3`, `VanillaMASAC` và `GPUHybridReplayBuffer

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; LEGACY, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `uav_network/algorithms/baselines/vanilla.py:91-94, 98, 117-159, 280-336.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Tập hợp lỗi cấu trúc và số học nghiêm trọng trong `VanillaMATD3`, `VanillaMASAC` và `GPUHybridReplayBuffer.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) - **`GPUHybridReplayBuffer.add_batch()` (`vanilla.py:117-135`):** Cắt lấy `[-self.capacity:]` nếu `batch > self.capacity`; dùng `_safe_fp16(x)` kiểm tra `torch.isfinite(x).all()` và `x.clamp(-65000.0, 65000.0).to(self.device, dtype=torch.float16, non_blocking=True)`. - **`GPUHybridReplayBuffer.sample()` (`vanilla.py:158`):** Kiểm tra `if self.size == 0 or batch_size < 1 or batch_size > self.size: raise ValueError(...)`. - **`VanillaMATD3` (`vanilla.py:288-336`) & `VanillaMASAC` (`vanilla_masac.py:137-191`):** - Lấy `terminated = batch.get("terminated", batch["dones"])` cho Bellman target `rewards + self.gamma * (1.0 - terminated) * ...`. - Mask `alive = (obs[..., 9] > 0.5)` (khi `obs.shape[-1] > 9`) cho cả `act`, target action, và actor update (ép `cont = 0`, `disc = SILENT one-hot`). - Tính actor loss bằng vòng CTDE per-agent `for i in range(obs.shape[1]):` giữ `c_i = act_cont.detach().clone(); c_i[:, i] = pred_cont[:, i]`, `d_i = act_disc.detach().clone(); d_i[:, i] = pred_disc[:,.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V2-C15 — Hàm thưởng Neighbor82 phạt `-10.0 * radio_energy` bao gồm cả công suất nghe/nhàn rỗi hằng số `radio_rx_idle` (~`-12.0/step`), tạo động cơ "chết sớm" và không ghi trọng số thưởng vào manifest

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/train_joint_radio_v345.py:46-65.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Unavoidable static radio IDLE draw was linearly penalized and encourages premature UAV death; fixed one shaping component only.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] Trong `scripts/gpu/effective_runtime_manifest_v378.py`: bổ sun.
- **Đã áp dụng hay không:** In Neighbor82 active reward, per-world pre-step alive IDLE baseline exempted from auxiliary energy penalty; energy battery still charged. Behavioral exploit not ruled out multi-seed..
- **Bằng chứng hoặc phép thử còn thiếu:** tests/test_v385_reward_and_bn_red.py::test_v2_c15_energy_reward_ignores_unavoidable_idle_drain_but_charges_tx.
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C18 — Mâu thuẫn schema trực tiếp giữa `train_localobs_v376.py` và `v380_neighbor82_schema.py` về cờ `prune_fixed_power_obs_v376` cho chế độ `learned_both

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/train_localobs_v376.py:18-63.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Mâu thuẫn schema trực tiếp giữa `train_localobs_v376.py` và `v380_neighbor82_schema.py` về cờ `prune_fixed_power_obs_v376` cho chế độ `learned_both.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] ### 3. Kiểm thử hồi quy (`pytest`) ```python def test_v2_c18_localobs_v376_and_v380_schema_parity_for_learned_both(tmp_path): cfg = { "schema": "V380_LOCAL_RADIO_MODE_NEIGHBOR82_100MW_V1", "enabled": True, "neighbor82_v377": True, "power_mode": "learned_both", "hello_frame_bytes": 82, "actor_obs_mode": "compact90", "act.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C19 — make_one_hop_world_v365()` truyền hằng số chết `steps=12` và khóa cứng môi trường vật lý ở `device='cpu'

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/one_hop_world_v365.py:208.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** make_one_hop_world_v365()` truyền hằng số chết `steps=12` và khóa cứng môi trường vật lý ở `device='cpu'.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] Trong `scripts/gpu/one_hop_world_v365.py:208`: truyền `p = make_world_params(envs=envs, steps=steps, seed=seed, device=device)`. ### 3. Kiểm thử hồi quy (`pytest`) [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C20 — effective_runtime_manifest_v378.py` chỉ đối chiếu 4 cờ so với V336 YAML, bỏ sót ~11 trường override của Neighbor82 trong danh sách `discrepancies

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/effective_runtime_manifest_v378.py:34-52.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** effective_runtime_manifest_v378.py` chỉ đối chiếu 4 cờ so với V336 YAML, bỏ sót ~11 trường override của Neighbor82 trong danh sách `discrepancies.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] Thay khối diff 4 trường thủ công tại L34–52 bằng `compute_effective_overrides(world_params, yaml_baseline_params)`. ### 3. Kiểm thử hồi quy (`pytest`) ```python def test_v2_c20_manifest_captures_all_11_neighbor82_overrides(): @dataclass class DummyParams: routing_profile: str = "dsdv"; decentralized_peer_select: bool = False hello90_only_v369: bool = False; data_power_control_v343: bool = False radio_listen_energy_v345: bool = False; neighbor82_v377: bool = False ack_power_w_v373: float = 0.1; gcs_hello_power_w_v373: float = 0.1 radio_rx_power_w_v345: float = 0.0; radio_idle_power_w_v345: float = 0.0 max_events: int = 4096 base = DummyParams() eff = DummyParams(routing_profile="neighbor82", decentralized_peer_select=True, data_power_control_v343=True, radio_listen_energy_v345=True, neighbor82_v377=True, radio_rx_power_w_v345=0.25,.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V2-C26 — BenchMARLMATD3Reference` thiếu phép chiếu đĩa đơn vị XY (`||xy|| <= 1`) và không mask `pre_tanh_reg` cho UAV cạn pin

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức HIGH.
- **Vị trí mã nguồn báo cáo:** uav_network/algorithms/baselines/benchmarl_matd3_reference.py:86-90, 134-138, 176-182.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** BenchMARLMATD3Reference` thiếu phép chiếu đĩa đơn vị XY (`||xy|| <= 1`) và không mask `pre_tanh_reg` cho UAV cạn pin.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) ```diff --- a/uav_network/algorithms/baselines/benchmarl_matd3_reference.py +++ b/uav_network/algorithms/baselines/benchmarl_matd3_reference.py @@ -76,6 +76,10 @@ class BenchMARLMATD3Reference: + @staticmethod + def _project_xy(xy: torch.Tensor) -> torch.Tensor: + return xy / torch.linalg.vector_norm(xy, dim=-1, keepdim=True).clamp_min(1.0) @@ -85,6 +89,7 @@ class BenchMARLMATD3Reference: xy=torch.tanh(z) if not deterministic: xy=(xy+torch.randn_like(xy)*self.exploration_noise_std).clamp(-1.,1.) + xy=self._project_xy(xy) @@ -135,7 +140,7 @@ class BenchMARLMATD3Reference: noise=(torch.randn_like(a)*self.target_noise_std).clamp(-self.target_noise_clip,self.target_noise_clip) - a=(a+noise).clamp(-1.,1.) + a=self._project_xy((a+noise).clamp(-1.,1.)) @@ -171,16 +176,22 @@ class BenchMARLMATD3Reference: for i,(actor,q1,opt) in enumerate(zip(self.actors,self.critics_q1,self.actor_opts)): + alive=(v['observation'][:,i,9:10]>0.5) + if not bool(alive.any()): + opt.zero_grad(set_to_none=True);.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V2-C27 — hello_data_experiment_v338.py` + `HelloPowerMATD3V337` dùng `done` (gồm truncation) thay vì `terminated` trong Bellman target và thiếu mask UAV cạn pin

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/hello_data_experiment_v338.py:236-238.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** hello_data_experiment_v338.py` + `HelloPowerMATD3V337` dùng `done` (gồm truncation) thay vì `terminated` trong Bellman target và thiếu mask UAV cạn pin.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] Trong `uav_network/algorithms/baselines/hello_power_matd3_v337.py`: thêm `_mask_dead_power(action, obs)` đặt `-1.0` cho UAV có `obs[..., 9] <= 0.5` (nếu `obs.shape[-1] > 9`), áp dụng cho `act()`, `next_act`, `own`; đổi đối số thứ 5 của `update()` thành `terminated`; và bọc actor update bằng `if bool(any_active.any()):` + `try ... finally` + `isfinite`/`error_if_nonfinite=True`. ### 3. Kiểm thử hồi quy (`pytest`) [code diff in original V382 ZIP] --- # WAVE 2 — P2 MAJOR / MEDIUM (ACTIVE NEIGHBOR82, SHARED CORE & LEGACY).
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V2-C28 — train_fullflow.py` và `train_fullflow_v336.py` cấm cứng `--save-checkpoint`, `--resume`, `--checkpoint-interval` trên cấu hình 20.000 episodes

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/train_fullflow.py:53, 66, 203-204.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** train_fullflow.py` và `train_fullflow_v336.py` cấm cứng `--save-checkpoint`, `--resume`, `--checkpoint-interval` trên cấu hình 20.000 episodes.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Root-Cause Patch) [code diff in original V382 ZIP] Áp dụng tương tự cho `scripts/gpu/train_fullflow_v336.py:67`. ### 3. Kiểm thử hồi quy (`pytest`) [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V3-C08 — pdr_offer_v251` gọi trước `_qpush_v67`, ghi nhận gói bị rớt đầy hàng đợi vào `pdr_gcs_offered` và để lại cohort mồ côi 10 giây

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/inject_v67.py:391-407`; `research/zhang_xue/src/zhang_xue/gpu/metrics_v312.py:45-50.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** pdr_offer_v251` gọi trước `_qpush_v67`, ghi nhận gói bị rớt đầy hàng đợi vào `pdr_gcs_offered` và để lại cohort mồ côi 10 giây.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V3-C09 — Vòng lặp đơn lượt `for r in range(dims.n_radio)` trong `_step_v67_lane` gây thiên lệch thứ tự chỉ số radio

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:790-865, 867-979.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Vòng lặp đơn lượt `for r in range(dims.n_radio)` trong `_step_v67_lane` gây thiên lệch thứ tự chỉ số radio.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py @@ -784,21 +784,35 @@ if dims.route_mode == 2: # Integrate all ongoing main and PHY sidecar frames up to the # event instant BEFORE any TX/ACK begins/ends at that timestamp. - _source_overlap_energy_v319(s,dims,e,t_min,tx_p) + _source_overlap_energy_v319(s, dims, e, t_min, tx_p, cca_th) s.now[e] = t_min ev = ev + 1 + # === Phase 1: All frame completions & channel releases at t_min FIRST === for r in range(dims.n_radio): if s.radio_alive[e, r] == wp.uint8(0): continue - # Original DSDV purge runs at 0.5s independent from - # periodic HELLO (0.5s + routing jitter). Do NOT alias them. + if s.deadline[e, r] == t_min and (int(s.state[e, r]) == ST_TX or int(s.state[e, r]) == ST_TX_ACK): + _finish_tx_v67(s, dims, e, r, noise_w, snr_th) + if dims.route_mode == 2: + for ack_k in range(SOURCE_PHY_ACK_CAP): + ack_index = r + ack_k * dims.n_radio + if s.direct_ac.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Global same-time event ordering per SimPy requires differential event traces and Warp schedule redesign; changing this without source-matched ordering would invalidate UavNetSim parity. No isolated RED reproducer was completed..

## V382-V3-C10 — Direct PHY ACK vi phạm bán song công (Half-Duplex) và bỏ qua chu kỳ poll 20 µs `source_listen_poll_due

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:251-306, 320, 420, 592-599` (đối chiếu `mac_v67.py:505-512`, `events_v67.py:795-813`, `third_party/UavNetSim/mac/csma_ca.py:188-210`).
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Direct PHY ACK vi phạm bán song công (Half-Duplex) và bỏ qua chu kỳ poll 20 µs `source_listen_poll_due.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py @@ -261,11 +261,27 @@ + ack_index = tx + ack_slot * dims.n_radio + if dims.neighbor82_v377 != 0: + # Physical single-transceiver half-duplex in Neighbor82: cannot start a + # Direct PHY ACK while main TX (or another single-channel ACK) is active. + busy_self = int(s.state[e, tx]) == ST_TX or int(s.state[e, tx]) == ST_TX_ACK + if (not busy_self) and dims.source_multichannel == 0: + for other_k in range(SOURCE_PHY_ACK_CAP): + if other_k != ack_slot and s.direct_ack_end[e, tx + other_k * dims.n_radio] != NEVER_US: + busy_self = True + break + if busy_self: + s.direct_ack_due[e, ack_index] = NEVER_US + s.direct_ack_end[e, ack_index] = NEVER_US + s.direct_ack_dst[e, ack_index] = wp.int8(-1) + s.direct_ack_pid[e, ack_index] = -1 + return if dims.overlap_weighted_sinr_optin != 0: for rx in range(dims.n_radio): if int(s.rx_lock[e, rx]) >= 0: _flush_rx_interf_.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Pinned UavNetSim implements independent PHY ACK sidecars. Universal half-duplex prohibition would deliberately diverge from source; must specify separate physical MAC mode and test against source..

## V382-V3-C15 — mission_v80.py` khóa cứng Neighbor82 & power control vào `device == 'cpu'` và cấm Moving PHY (`source_dynamic_phy_v330`)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:48-95, 165-193.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** mission_v80.py` khóa cứng Neighbor82 & power control vào `device == 'cpu'` và cấm Moving PHY (`source_dynamic_phy_v330`).
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py +++ b/research/zhang_xue/src/zhang_xue/gpu/mission_v80.py @@ -49,54 +49,47 @@ if self.neighbor82_v377 and ( self.hello90_only_v369 or not self.obs_schema_v2 or - self.device!='cpu' or self.routing_profile not in ('dsdv','neighbor82') or - not self.hello_power_control_v337 or - self.source_dynamic_phy_v330): - raise ValueError("V377 neighbor82 requires CPU, 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor") + self.routing_profile not in ('dsdv','neighbor82') or + not self.hello_power_control_v337): + raise ValueError("V377 neighbor82 requires 20B decoded HELLO telemetry, source-compatible MAC, Zhang actor") @@ -64,7 +63,7 @@ - if self.hello_power_control_v337 and (self.routing_profile not in ('dsdv','neighbor82') or self.source_dynamic_phy_v330 or self.tx_power_w!=0.1): - raise ValueError('HELLO power requires mode-2 packet MAC (DSDV or Neighbor82), 0.1W reference and V330 disabled') + if self.hello_power_co.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** GPU/CUDA parity cannot be established from CPU-only Warp sandbox; needs CUDA driver, Nsight timing, memory and source packet trace..

## V382-V3-C16 — cw_inclusive_upper = 1` mặc định rút backoff `[0, CW]` lệch so với UavNetSim `randint(0, CW - 1)

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/runtime_v67.py:183`; `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:45-47`; `third_party/UavNetSim/mac/csma_ca.py:68-70.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** cw_inclusive_upper = 1` mặc định rút backoff `[0, CW]` lệch so với UavNetSim `randint(0, CW - 1).
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V3-C18 — Khóa cứng `r == 6` / `6` UAV trong các kernel mở rộng; rớt âm thầm `PKT_E2E_ACK` khi đầy queue và đẩy lùi `gcs_last_rx_us

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/gcs_rf_v323.py:18`; `research/zhang_xue/src/zhang_xue/gpu/kernels/phy_motion_v330.py:27, 30, 47`; `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:36, 57`; `scripts/.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Original MAC queue always dropped E2E ACK when full even if nonactive DATA available, causing pending watermark stall.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] *(Đồng bộ tham số `n_uav` / `gcs_id` cho `gcs_rf_v323.p.
- **Đã áp dụng hay không:** Custom E2E ACK can evict latest nonactive DATA when queue full; protects active slot; Source hop PHY ACK unchanged. Hardcoded 6/timestamp issues unaddressed..
- **Bằng chứng hoặc phép thử còn thiếu:** tests/test_v385_ack_full_queue.py.
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V3-C19 — Cụm lỗi còn mở ở nhánh `LEGACY` / `SHARED_CORE` (`ST_TX_ACK` sau `ST_IDLE`, DSDV purge vô hạn, `_sum_interf_v67` sai kênh đa kênh, ghi lặp `q_expiry`/`next_pid`)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:219-227, 419, 429, 443` (`D3-C11`).
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Cụm lỗi còn mở ở nhánh `LEGACY` / `SHARED_CORE` (`ST_TX_ACK` sau `ST_IDLE`, DSDV purge vô hạn, `_sum_interf_v67` sai kênh đa kênh, ghi lặp `q_expiry`/`next_pid`).
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/routing_v312.py @@ -119,12 +119,11 @@.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V3-C20 — _deliver_data_v67` so sánh `np_v > old_pos` trên EWMA suy giảm 256× và cộng dồn sai đơn vị `gcs_max_gain_v364

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:704-726.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** _deliver_data_v67` so sánh `np_v > old_pos` trên EWMA suy giảm 256× và cộng dồn sai đơn vị `gcs_max_gain_v364.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] *(Đồng bộ khai báo `wp.array(dtype=wp.float32)` tại `state_v67.py:258-259`, khởi tạo `0.0` tại `reset_v67.py:94-95`, và đọc float tại `train_one_hop_power_v365.py:339-340,368-369` & `train_joint_radio_v345.py:93-94,141-142`.)* ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py @@ -701,27 +701,45 @@ # metrics separate: raw packets, newly accepted DS entries, # and the number of actual increments in MAX counts. - if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg): + if new_info != 0: if rx == dims.gcs_id: wp.atomic_add(s.gcs_novel_evidence_v362, e, 1) else: wp.atomic_add(s.peer_novel_evidence_v364, e, 1) - prev_pmax = old_pos - prev_nmax = old_neg - for other in range(dims.n_uav): - if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0: - prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid])) - prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V3-C24 — compute_channel_gain_v67` bản Warp không đảm bảo đối xứng `gain[i,j] == gain[j,i]` tại biên tòa nhà

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py:177-236` (đối chiếu bản NumPy đối xứng tại `phy_v67.py:73, 123-124`).
- **Nguyên nhân cáo buộc V382 / điều đã biết:** compute_channel_gain_v67` bản Warp không đảm bảo đối xứng `gain[i,j] == gain[j,i]` tại biên tòa nhà.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/phy_v67.py @@ -183,26 +183,33 @@ if _in_blackout_v67(xj, yj, grid_w, cell_size_m, blackout_xy, n_bo, blackout_r, e * bo_stride, bo_stride, blackout_shape_id) == 1: gain[e, i, j] = 0.0 continue - dx, dy, dz = xj - xi, yj - yi, zj - zi + # Canonicalize ray endpoints min(i,j) -> max(i,j) for bit-exact EM reciprocity + # while preserving race-free row ownership of gain[e, i, :]. + if i < j: + ax, ay, az = xi, yi, zi + bx_p, by_p, bz_p = xj, yj, zj + else: + ax, ay, az = xj, yj, zj + bx_p, by_p, bz_p = xi, yi, zi + dx, dy, dz = bx_p - ax, by_p - ay, bz_p - az dist = wp.max(1.0, wp.sqrt(dx * dx + dy * dy + dz * dz)) n_blocks = int(0) a = dx * dx + dy * dy roof_db = float(0.0) horizontal = wp.sqrt(a) for b in range(n_bld): bx, by, br, bh = buildings[e * b_stride + b, 0], buildings[e * b_stride + b, 1], buildings[e * b_stride + b, 2], buildings[e * b_stride + b, 3] if obstacl.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** 128 random 3-node/rectangle Warp CPU adversarial samples were exactly symmetric before changes (test_v385_wave1_red.py); allegation not independently reproduced; additional tangency/Ulp boundary case needed..

## V382-V3-C25 — Lệch `328 us` giữa `hello_rx_at_us` (TX start) và `route_expiry` (TX end + TTL) trong action mask Neighbor82

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** scripts/gpu/one_hop_world_v365.py:50-59`; `research/zhang_xue/src/zhang_xue/gpu/kernels/dest_v341.py:20-26, 39-43`; `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:428, 578`; `research/zhang_xue/src/zhang_xue/gp.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Lệch `328 us` giữa `hello_rx_at_us` (TX start) và `route_expiry` (TX end + TTL) trong action mask Neighbor82.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) [code diff in original V382 ZIP] [code diff in original V382 ZIP] ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V3-C26 — stats_retry` đếm thừa lần drop cuối (+25%) và `_v316_direct_ack_airtime_carry` không kiểm tra `radio_alive

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py:239-248, 756, 921, 952.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** stats_retry` đếm thừa lần drop cuối (+25%) và `_v316_direct_ack_airtime_carry` không kiểm tra `radio_alive.
- **Phương án ghi trong ZIP V382 (True):** ### 2. Bản vá hợp nhất chuẩn V382 (Unified Diff) ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/events_v67.py @@ -239,6 +239,8 @@ def _v316_direct_ack_airtime_carry(s: NetworkBuffersV67, dims: SimDimsV67, e: int, r: int) -> int: """All source direct PHY ACK airtime sidecars billed independently.""" + if s.radio_alive[e, r] == wp.uint8(0): + return 0 billed = int(0) @@ -918,8 +920,7 @@ elif st == ST_WAIT_ACK and s.deadline[e, r] == t_min: ret = int(s.retries[e, r]) + 1 s.retries[e, r] = wp.uint8(ret) - wp.atomic_add(s.stats_retry, e, 1) if ret >= dims.max_retx: wp.atomic_add(s.stats_drop, e, 1) @@ -942,6 +943,8 @@ s.retries[e, r] = wp.uint8(0) s.frozen[e, r] = wp.uint8(0) s.backoff_rem[e, r] = 0 + else: + wp.atomic_add(s.stats_retry, e, 1) s.state[e, r] = wp.int8(ST_IDLE) s.deadline[e, r] = NEVER_US if dims.decouple_wait_ack != 0 and s.wait_ack_deadline[e, r] == t_min: ret = int(s.retries[e, r]) + 1 s.retries[e, r] = wp.uint8(ret) - wp.atomic_add(s.stats_retry.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C03 — Lỗ hổng khai thác thưởng phát hiện lặp vô hạn (Discovery Reward Oscillation Farming) trong `mission_v288.py

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81, 106-116.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Lỗ hổng khai thác thưởng phát hiện lặp vô hạn (Discovery Reward Oscillation Farming) trong `mission_v288.py.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** - Chạy episode 30 bước với 1 UAV bay qua ô mục tiêu $c$ tại bước 1 (`p_c >= threshold` → `crossings == 1`), rời xa đến khi AoI kéo `p_c < threshold`, rồi quay lại bước 20 (`p_c >= threshold` lần 2): khẳng định tổng `sum(crossings[:, c]) == 1` trên toàn episode. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C05 — apply_ack_extra_energy_v373` đặt `net.overflow[e] = 1` sau `reject_mac_overflow_v248`, bỏ lọt bước tràn airtime ACK

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:280-301.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** apply_ack_extra_energy_v373` đặt `net.overflow[e] = 1` sau `reject_mac_overflow_v248`, bỏ lọt bước tràn airtime ACK.
- **Phương án ghi trong ZIP V382 (False):** No issue-specific method in V382 synthesized plan; see arbiter/original source..
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C06 — No-Shield chỉ kiểm tra điểm cuối (`swept_penalty_optin=False`) gây xuyên góc tòa nhà / va chạm đối đầu, ghi đè bitmask `safety_reason` và hardcode trọng số phạt `(30.0, 20.0)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:23, 319-325, 375-390.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** No-Shield chỉ kiểm tra điểm cuối (`swept_penalty_optin=False`) gây xuyên góc tòa nhà / va chạm đối đầu, ghi đè bitmask `safety_reason` và hardcode trọng số phạt `(30.0, 20.0).
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py +++ b/research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py @@ -42,6 +42,7 @@ for u in range(6): + moved_mask[e, u] = wp.uint8(0) if battery[e, u] <= 0.0: ... continue + moved_mask[e, u] = wp.uint8(1) # (C17: remove + pa_dc_w * air_s; debit flight+avionics only via _kahan_debit_battery_v382) @@ -88,20 +89,33 @@ @wp.kernel def _zhang_penalty_v284( positions: wp.array3d(dtype=wp.float32), - battery: wp.array2d(dtype=wp.float32), + moved_mask: wp.array2d(dtype=wp.uint8), buildings: wp.array2d(dtype=wp.float32), n_build: int, b_stride: int, safe_d: float, reward: wp.array(dtype=wp.float32), reward_components: wp.array2d(dtype=wp.float32), - safety_reason: wp.array(dtype=wp.uint8), + zhang_violation_flags: wp.array(dtype=wp.uint8), zhang_violations: wp.array2d(dtype=wp.int32), + pair_viol_mask: wp.array(dtype=wp.int32), blocked: wp.array(dtype=wp.uint8), w_obs: float, w_pair: float.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Swept collision penalty currently an explicit opt-in; enabling for default Zhang changes reward model versus frozen Eq29–32 endpoint policy. Needs user-defined physics policy and held-out control ablation..

## V382-V4-C08 — _zhang_penalty_v284` miễn phạt ở bước cạn pin cuối cùng (Final-Step Penalty Escape) và bỏ qua va chạm với UAV đã hết pin

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:34-50, 72-73, 98-99, 144-145, 182-183.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** _zhang_penalty_v284` miễn phạt ở bước cạn pin cuối cùng (Final-Step Penalty Escape) và bỏ qua va chạm với UAV đã hết pin.
- **Phương án ghi trong ZIP V382 (False):** No issue-specific method in V382 synthesized plan; see arbiter/original source..
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C10 — Xung đột sentinel `(0, 0, 0)`, xếp hạng sai theo tâm `d2` thay vì mép `edge2` trong `zhang_obstacle3_v332.py`, và `peer_fov` không lọc UAV hết pin

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 55-75.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Legacy (0,0,0) padding equals valid centered obstacle; center ranking differs from edge distance recognition.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] *(Trong `zhang_peer_fov_v333.py`: bỏ qua đồng đội `v` nếu `battery[e, v] <= 0.0`, và dùng sentinel `(1.0, 1.0, 1.0)` cho khe trống.)* - **Kiểm thử hồi quy vật lý (`pytest`):** - Đặt UAV ở vùng trống không có tòa nhà trong FoV: xác nhận cả 10 khe trả về `(1.0, 1.0, 1.0)` (tách biệt hoàn toàn với `(0.0, 0.0, 0.0)` khi ở tâm tòa nhà). - Đặt 1 tòa nhà rộng có biên cách UAV `5 m` (tâm cách `60 m`) và 1 tòa nhà nhỏ có biên cách `30 m` (tâm cách `40 m`): xác nhận khe 0 chọn tòa nhà có biên `5 m`. ---.
- **Đã áp dụng hay không:** Neighbor82 obstacle3 uses sentinel (1,1,1) and nearest-edge ranking; legacy V332 remains frozen; peer-dead FoV filtering and paper semantics open..
- **Bằng chứng hoặc phép thử còn thiếu:** tests/test_v385_active_obstacle_edge.py.
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C11 — roof_diffraction_v250.py` trả về `0.0 dB` khi cả hai đầu mút nằm trong tòa nhà và dùng khoảng cách ngang 2D thay vì đường xiên 3D (sai số `+4.54 dB` tới `+9.05 dB`)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/roof_diffraction_v250.py:23-49, 54-90.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** roof_diffraction_v250.py` trả về `0.0 dB` khi cả hai đầu mút nằm trong tòa nhà và dùng khoảng cách ngang 2D thay vì đường xiên 3D (sai số `+4.54 dB` tới `+9.05 dB`).
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] *(Áp dụng đồng nhất công thức `slant_factor` và `INDOOR_OCCLUSION_LOSS_DB` trong `@wp.func _roof_loss_rect_v250` và `_roof_edge_v250`.)* - **Kiểm thử hồi quy vật lý (`pytest`):** 1. Đặt cả TX và RX bên trong tòa nhà (`z0 = 10 m, z1 = 15 m < roof = 30 m`): khẳng định `roof_loss_rect_db == 60.0 dB` (và GPU khớp CPU tuyệt đối). 2. Đặt liên kết nghiêng 45° qua cạnh mái: khẳng định $v_{3D} = v_{2D} \cos^{3/2}(45^\circ)$ khớp ITU-R P.526-16 với sai số $< 10^{-4}$ dB. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V4-C12 — _compute_zhang_reward_v288` bỏ qua hệ số fixed-point UQ8.8 (`/256.0`) và suy hao AoI (`ds_aoi_eta`) khi `static_raw_count=False

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74, 135-138.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** _compute_zhang_reward_v288` bỏ qua hệ số fixed-point UQ8.8 (`/256.0`) và suy hao AoI (`ds_aoi_eta`) khi `static_raw_count=False.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** - Ghi 1 quan sát UQ8.8 (`ledger_pos = 256`, `ledger_neg = 0`, `gen = cur_step`, `static_raw_count = 0`): xác nhận `p_c` khớp đúng công thức Dempster-Shafer với `pos = 1.0` (không bị khuếch đại 256× thành `256.0` làm bão hòa `p_c -> 1.0` ngay lập tức). ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C14 — Xung đột băm đại số XOR 32-bit `(seed ^ world_episode)` trong `_v232_unit_counter` và RNG sinh cảnh non-V240

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/random_scene_v230.py:12-21, 79-85.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Xung đột băm đại số XOR 32-bit `(seed ^ world_episode)` trong `_v232_unit_counter` và RNG sinh cảnh non-V240.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] *(Thay thế hàm tạo seed hình học tương ứng bằng `_v242_geometry_seed`.)* - **Kiểm thử hồi quy vật lý (`pytest`):** - Kiểm tra 10.000 cặp `(seed, episode_id, env_id)` có tính đối xứng XOR (ví dụ `(seed=1, ep=2)` vs `(seed=2, ep=1)`): xác nhận 0 vụ va chạm seed / bản đồ trùng lặp. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V4-C16 — Rò rỉ Oracle niềm tin toàn đội (Global Team-Belief Leak) trong `mission_v288.py` được kích hoạt trực tiếp trên `RadioListenWorldV345` / `OneHopWorldV365

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `scripts/gpu/radio_listen_world_v345.py:67-80.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Rò rỉ Oracle niềm tin toàn đội (Global Team-Belief Leak) trong `mission_v288.py` được kích hoạt trực tiếp trên `RadioListenWorldV345` / `OneHopWorldV365.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] Áp dụng tương tự `recv = 6 if use_gcs_belief != 0 else u` trong `_zhang_local_coverage_v288`, và truyền `use_gcs_belief = 0 if getattr(self.params, "zhang_oracle_team_belief_optin", False) else 1` tại `radio_listen_world_v345.py` và `one_hop_world_v365.py`. - **Kiểm thử hồi quy vật lý (`pytest`):** - Tắt toàn bộ liên kết radio (`gain[:, :, :] = 0.0` hoặc blackout 100%), cho UAV 0 cảm biến trúng mục tiêu tại ô $c$: khẳng định với `use_gcs_belief=1`, `crossings[e, c] == 0` và phần thưởng khám phá bằng `0.0` cho đến khi gói tin thực sự được giải mã tại GCS (`recv == 6`). ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C17 — Tách rời kế toán TX baseline `1.0 W` khỏi PA delta, direct ACK phi bán song công vượt `steady_full_step_reserve_j` và crash `V373 negative energy

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v80.py:146-151, 286-325.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Tách rời kế toán TX baseline `1.0 W` khỏi PA delta, direct ACK phi bán song công vượt `steady_full_step_reserve_j` và crash `V373 negative energy.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] *(Tại điểm kết thúc/hủy `rx_lock[e, r]` trong `events_v67.py`, cộng `wp.clamp(s.now[e] - rx_start, 0, dur_us)` vào `s.rx_busy_airtime_us[e, r]` bất kể `rx_corrupt` là `0` hay `1`, và dọn carry phần cuối cửa sổ tương tự `rx_decoded_airtime_us`.)* ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_energy_v252.py @@ -40,0 +41,61 @@ + @wp.kernel + def snapshot_pre_mac_alive_v382( + net: NetworkBuffersV67, blocked: wp.array(dtype=wp.uint8), + ): + e, u = wp.tid() + if blocked[e] =.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C20 — radio_listen_v345.py` đánh giá thấp năng lượng RX (gán gói va chạm/lỗi về `P_IDLE`) và giả định bán song công trái với mode-2 direct ACK

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/radio_listen_v345.py:4-7, 21-27.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** radio_listen_v345.py` đánh giá thấp năng lượng RX (gán gói va chạm/lỗi về `P_IDLE`) và giả định bán song công trái với mode-2 direct ACK.
- **Phương án ghi trong ZIP V382 (False):** No issue-specific method in V382 synthesized plan; see arbiter/original source..
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** UavNetSim source ACK sidecar is not physical exclusive RF transceiver; V384 RX union fixes energy model only. Half-duplex model remains science-specific..

## V382-V4-C21 — Shield V79 (`_safe_xy_v79`, `_pair_safe_v79`, `_move_v79`) hardcode `dt = 1.0`, sai lệch góc vuông vs bo tròn `0.828 m`, và công thức phanh L2 không đồng nhất

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py:62-126, 178-194, 228.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Shield V79 (`_safe_xy_v79`, `_pair_safe_v79`, `_move_v79`) hardcode `dt = 1.0`, sai lệch góc vuông vs bo tròn `0.828 m`, và công thức phanh L2 không đồng nhất.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** 1. Cho UAV bay song song biên $x = 5\text{ m}$ với $v = (0, 15)\text{ m/s}$: khẳng định không bị shield chặn sai do phanh biên (vì $v_x = 0 \implies b_{x,\text{lo}} = 0$). 2. Cho UAV bay cách góc tòa nhà đúng `2.2 m` (ngoài vòng bo `2.0 m` nhưng trong AABB mở rộng `2.828 m`): khẳng định shield chấp nhận đường bay hợp lệ. 3. Chạy `mission_v79_kernels` với `dt_s = 0.5`: khẳng định năng lượng tiê.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C22 — Hằng số Zeng (2019) bị hardcode trên GPU và bỏ qua công suất gia tốc/nghiêng lực đẩy (`enable_accel_energy=False`, sai số tới `+94.1%`)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_no_shield_v284.py:38-44.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Hằng số Zeng (2019) bị hardcode trên GPU và bỏ qua công suất gia tốc/nghiêng lực đẩy (`enable_accel_energy=False`, sai số tới `+94.1%`).
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** - Quét 50 cặp ngẫu nhiên `(v_prev_xy, v_new_xy, dt_s)` với `enable_accel_energy=True`: khẳng định đầu ra GPU `_zeng_power_with_accel_w` khớp `rotary_energy.zeng_propulsion_power_with_accel_w` với sai số tương đối $< 10^{-5}$. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C23 — Lệch trần `fov_radius_m` (`250 m` vs `200 m`), âm thầm đổi luồng RNG khi `fov_radius_m != 50.0, scene_v240=False` và bất nhất hình học va chạm 2D vs 3D

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:28-29, 44-48.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Lệch trần `fov_radius_m` (`250 m` vs `200 m`), âm thầm đổi luồng RNG khi `fov_radius_m != 50.0, scene_v240=False` và bất nhất hình học va chạm 2D vs 3D.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** 1. Khởi tạo với `fov_radius_m = 250.0`: không ném lỗi tại `obstacle3_from_world_v332`, `v286`, `v287`; với `250.1` thì ném `ValueError`. 2. So sánh kết quả cảm biến tại `fov_radius_m = 50.0001` (`sensing_v267`, `scene_v240=True`) vs `fov_radius_m = 50.0` (`sensing_v249`): khẳng định phân phối RNG đồng nhất (không rơi ngược về RNG V79). 3. Đặt `building_nfz_2d=False`, UAV bay ở `z = 100 m` trên tòa nhà `roof_h = 40 m`: khẳng định không bị phạt va chạm tòa nhà; hạ xuống `z = 35 m` → bị phạt. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V4-C25 — WarpParallelMissionV79.step()` gọi `_candidate_v78` hardcode `v_max = 15.0, a_max = 5.0`, bỏ qua `params

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v79.py:393-399.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** WarpParallelMissionV79.step()` gọi `_candidate_v78` hardcode `v_max = 15.0, a_max = 5.0`, bỏ qua `params.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] *(Gọi `_candidate_v79` với `float(p.dt_s), float(p.v_max_mps), float(p.a_max_mps2)` trong `mission_v79.py`.)* - **Kiểm thử hồi quy vật lý (`pytest`):** - Khởi tạo `WarpParallelMissionV79` với `v_max_mps=25.0, a_max_mps2=8.0, dt_s=0.5`, truyền action `[1.0, 0.0]` từ `v=0`: khẳng định `cand[e, u, 0] == pytest.approx(4.0)` (không bị kẹp về `5.0` của `dt=1.0` hay `15.0`). ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V4-C26 — third_party/UavNetSim/energy/energy_model.py` không trừ pin trong `energy_monitor()`, crash `TypeError` trong `test()`, bất ổn số học induced power & lệch `8.14×` công suất treo

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `third_party/UavNetSim/energy/energy_model.py:52-83.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** third_party/UavNetSim/energy/energy_model.py` không trừ pin trong `energy_monitor()`, crash `TypeError` trong `test()`, bất ổn số học induced power & lệch `8.14×` công suất treo.
- **Phương án ghi trong ZIP V382 (True):** **Bản vá hợp nhất (Unified Diff trên V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] - **Kiểm thử hồi quy vật lý (`pytest`):** - Chạy `UavNetSim` `EnergyModel` trong 10 tick (1.0 s) ở $V = 0\text{ m/s}$: khẳng định `power_consumption(0.0)` khớp $P_0 + P_i \approx 168.49\text{ W}$.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V5-C01 — Hover-Farming & 5× Peer Gossip-Farming qua `gcs_max_gain_v364` và `peer_max_gain_v364` tuyến tính không có cooldown

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py:704-726.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Hover-Farming & 5× Peer Gossip-Farming qua `gcs_max_gain_v364` và `peer_max_gain_v364` tuyến tính không có cooldown.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py @@ -704,24 +704,37 @@ if new_info != 0 and (int(np_v) > old_pos or int(nn_v) > old_neg): if rx == dims.gcs_id: wp.atomic_add(s.gcs_novel_evidence_v362, e, 1) else: wp.atomic_add(s.peer_novel_evidence_v364, e, 1) - prev_pmax = old_pos - prev_nmax = old_neg + # V383 (C01+C13): Tính mức giảm bất định đơn điệu ΔU_GCS ∈ [0, 1]/ô + # dựa trên UQ8.8 thực tế (hoặc raw count khi static_raw_count != 0). + post_pmax = float(0.0) + post_nmax = float(0.0) + now_s = float(s.now[e]) * 1.0e-6 for other in range(dims.n_uav): - if other != org and int(s.ledger_gen[e, rx, other, cid]) >= 0: - prev_pmax = wp.max(prev_pmax, int(s.ledger_pos[e, rx, other, cid])) - prev_nmax = wp.max(prev_nmax, int(s.ledger_neg[e, rx, other, cid])) - gain_pos = wp.max(0, int(np_v) - prev_pmax) - gain_neg = wp.max(0, int(nn_v) - prev_nmax) - gain_counts = gain_pos + gain_neg - if gain_counts > 0: - if.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Continuous genuine sensor revisits increment raw positive/negative counts. Permanent anti-spam latch would change Zhang Eq28 scientific objective; define novel-information credit policy explicitly and ablate..

## V382-V5-C02 — Phần thưởng `r2` (`OMEGA2_V288=10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e,c]`, cho phép farm vô hạn và thưởng trực tiếp False Positive

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:78-81, 108.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Phần thưởng `r2` (`OMEGA2_V288=10.0`) không chốt (unlatched) và bỏ qua ground-truth `truth[e,c]`, cho phép farm vô hạn và thưởng trực tiếp False Positive.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Chuỗi $m_T = [0.85, 0.70, 0.85, 0.70, 0.85]$ trên ô có `truth=1` chỉ tạo đúng `crossings == 1`; trên ô `truth=0` tạo `crossings == 0` với `require_truth=1`. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Zhang Eq28 rewards threshold crossings (not known truth); permanent truth/latch patch from V382 cannot claim paper fidelity. Need separate objective and multi-seed falsification tests..

## V382-V5-C03 — Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82, gây double-counting với `_reward_v79` và thiếu reset ô theo Xue Eq. (12)

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức CRITICAL.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:62-77, 107-116.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Omniscient Global Fusion trong `mission_v288.py` bỏ qua hoàn toàn mạng 802.11b/Neighbor82, gây double-counting với `_reward_v79` và thiếu reset ô theo Xue Eq. (12).
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v288.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v288.py @@ -60,25 +60,39 @@ - p = float(0.0) - n = float(0.0) + # V383 (C03+C13): Đọc duy nhất GCS ledger (rx = gcs_id = n_uav), tuyệt đối không đọc + # trực tiếp sổ cái cục bộ của UAV (loại bỏ oracle truyền thông). + p = float(0.0) + n = float(0.0) + now_s = float(net.now[e]) * 1.0e-6 for u in range(n_uav): - g = int(net.ledger_gen[e, u, u, c]) + g = int(net.ledger_gen[e, gcs_id, u, c]) if g >= 0: - pu = float(net.ledger_pos[e, u, u, c]) - nu = float(net.ledger_neg[e, u, u, c]) + pu = float(net.ledger_pos[e, gcs_id, u, c]) + nu = float(net.ledger_neg[e, gcs_id, u, c]) + if static_raw_count == 0: + age = wp.max(0.0, now_s - float(g)) + dec = wp.exp(-ds_aoi_eta * age) + pu = (pu / 256.0) * dec + nu = (nu / 256.0) * dec if zhang_max != 0: p = wp.max(p, pu) n = wp.max(n, nu) else: p += pu n += nu ds = _ds_v79(p, n, logmf, logme) - deltas += prev_u[e, c] - ds[2] .
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Packet novelty, information novelty and threshold-crossing reward are distinct; preventing legitimate new measurements requires a formal application reward objective rather than generic dedup..

## V382-V5-C04 — Production Neighbor82 vô hiệu hóa hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`, `aoi_ewma=True` cứng) và công thức count-aging sai lệch tới +80.8% so với Xue Eq. (9)

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_parameters.py:15-16.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Production Neighbor82 vô hiệu hóa hoàn toàn Xue (2026) AoI-DS (`ds_aoi_eta=0.0`, `aoi_ewma=True` cứng) và công thức count-aging sai lệch tới +80.8% so với Xue Eq. (9).
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] [code diff in original V382 ZIP] ```diff --- a/research/zhang_xue/src/zhang_xue/dempster_shafer.py +++ b/research/zhang_xue/src/zhang_xue/dempster_shafer.py @@ -68,14 +68,26 @@ def discount_mass_xue_eq9(m_t: float, m_e: float, m_u: float, eta: float, dt_s: float) -> tuple[float, float, float]: """Chiết khấu khối lượng Shafer chính xác (Xue Eq. 9): m'(A) = psi * m(A), m'(Θ) = 1 - psi + psi*m(Θ).""" psi = math.exp(-max(0.0, eta) * max(0.0, dt_s)).
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C07 — Zero-padding `(0.0, 0.0, 0.0)` cho các slot tòa nhà trống gây aliasing với tâm tòa nhà và rò rỉ tọa độ tâm `(cx, cy)` không qua che khuất 3D

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py:37-40, 49-75.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** The same zero-padding ambiguity as V4-C10 occurs in actor observation; midpoint semantic detection without occlusion is deliberately an abstract sensor..
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Kh.
- **Đã áp dụng hay không:** Neighbor82 obstacle sentinel now (1,1,1), no empty/center alias; full 3D occlusion semantics not proven, remains a separate sensing model choice..
- **Bằng chứng hoặc phép thử còn thiếu:** tests/test_v385_active_obstacle_edge.py.
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C08 — Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50m (`obs[14:16]`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội truyền về

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/zhang_local_ds_v280.py:33-41.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Actor 88D/89D/90D chỉ quan sát duy nhất 1 ô DS cục bộ 50m (`obs[14:16]`), mù hoàn toàn với phần còn lại của FoV và bằng chứng đồng đội truyền về.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** ```diff --- a/research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_local_ds_v280.py +++ b/research/zhang_xue/src/zhang_xue/gpu/kernels/zhang_local_ds_v280.py @@ -20,25 +20,62 @@ @wp.kernel - def zhang_local_ds_v280(net: NetworkBuffersV67, cell_id: wp.array2d(dtype=wp.int32), - logmf: float, logme: float, out: wp.array3d(dtype=wp.float32)): + def zhang_local_ds_v383( + net: NetworkBuffersV67, cell_id: wp.array2d(dtype=wp.int32), + grid_w: int, grid_h: int, n_uav: int, zhang_max: int, + static_raw_count: int, ds_aoi_eta: float, + logmf: float, logme: float, out: wp.array3d(dtype=wp.float32), + ): e, u = wp.tid() cid = cell_id[e, u] + cx = cid % grid_w + cy = cid // grid_w + now_s = float(net.now[e]) * 1.0e-6 + # 18D: 3x3 local patch [m(F)=ds[0], m(U)=ds[2]], OOB -> (0.0, 0.0) + k = int(0) + for dy in range(-1, 2): + for dx in range(-1, 2): + nx = cx + dx + ny = cy + dy + if 0 <= nx and nx < grid_w and 0 <= ny and ny < grid_h: + nc = ny * grid_w + nx + ds = _fuse_ledger_cell_v383(net, e, u, nc, .
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C09 — Bão hòa đặc trưng quan sát (`obs[11:14]`) và giữ lại 3 chiều `mission_mask` legacy (`obs[77:80]`) mâu thuẫn với `hop_mask_v365` 1-hop

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; ACTIVE_NEIGHBOR82, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v79_reset_obs.py:208-252.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Bão hòa đặc trưng quan sát (`obs[11:14]`) và giữ lại 3 chiều `mission_mask` legacy (`obs[77:80]`) mâu thuẫn với `hop_mask_v365` 1-hop.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Trên mọi cấu hình (`enable_data_mule ∈ {0, 1}`, `n_uav = 6`), `0.0 <= obs[..., 11:14] <= 1.0` luôn thỏa mãn. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Current code already bounds obs[11] with min(1), obs[12] denominator accounts 6×400×7, and obs[13] <=6/7; specific >1 reproduction missing. Remaining 3D constant-mask claim requires stochastic mode proof..

## V382-V5-C10 — Module `ds_correlation_mitigation.py` hoàn toàn không được nối vào runtime GPU; `cooldown_steps=0` cho phép bùng phát False Positive chỉ sau 2 bước

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/mission/ds_correlation_mitigation.py:55-153.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Module `ds_correlation_mitigation.py` hoàn toàn không được nối vào runtime GPU; `cooldown_steps=0` cho phép bùng phát False Positive chỉ sau 2 bước.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Với $\rho = 0.7, \Delta t = 1$: $w_{\text{eff}} = (1 - 0.7)/(1 + 0.7) = 3/17 \approx 0.17647$; gọi `reset()` xóa sạch `len(uav_pos_mask) == 0`; ở mode static raw-count, quét liên tiếp tại cùng ô trong `< 5` bước bị chặn hoàn toàn. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C11 — Sai lệch nghiêm trọng CPU vs GPU trong DS fusion, thứ tự bước chuyển trạng thái, action mask và rò rỉ oracle pin đồng đội

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - CPU: `research/zhang_xue/src/zhang_xue/environment/observations.py:18, 33, 120, 129, 153.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Sai lệch nghiêm trọng CPU vs GPU trong DS fusion, thứ tự bước chuyển trạng thái, action mask và rò rỉ oracle pin đồng đội.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Đặt `self.battery_j[peer] = 0.0` khi HELLO của `peer` vẫn còn trong `hello_timeout_s` $\implies \Delta \text{obs}_{\text{actor}} \equiv 0$; mọi bản tin `sent_at > now` đều bị bỏ qua. ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..

## V382-V5-C12 — Cụm lỗi tính toán Metrics & Đánh giá thực nghiệm (`dual_fidelity_eval.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`, `source_workload_v330.py`, `telemetry.py`)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `uav_network/experiments/dual_fidelity_eval.py:67-94.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Cụm lỗi tính toán Metrics & Đánh giá thực nghiệm (`dual_fidelity_eval.py`, `episode_metrics_v87.py`, `v177_model_metrics.py`, `source_workload_v330.py`, `telemetry.py`).
- **Phương án ghi trong ZIP V382 (True):** **Hợp nhất:** `np.percentile(pooled, 95)` khi có `aoi_samples_s`, còn khi thiếu trả về `None` (fail-closed như Fix A). 2. **`dual_fidelity_eval.py` (`mission_success_rate_pct` & `precision`):** Kết hợp `safety_violations == 0` (Fix B) + `total_targets > 0` (Fix A) cho `mission_success_rate_pct`; dùng `100.0 * tp_confirmed / (tp_confirmed + tot_fp)` khi `tp_confirmed + tot_fp > 0` else `None` (chặn cứng $\le 100\%$). 3. **`source_workload_v330.py`:** Dùng `try ... finally` của Fix B để luôn khôi phục `net.dims.data_header_us`, thêm `pdr_valid = (generated > 0) and (overflow == 0)`, và trộn băm seed (`hash/splitmix`) để khử tương quan `(seed, source)`. 4. **`telemetry.py`:** Kết hợp trọng số theo `first_discovery_to_delivery_count` (Fix B) với kiểm tra `count > 0` và `math.isfinite` (Fix A). - **Quyết định Hợp nhất (Hybrid A+B):** Tổng hợp toàn bộ điểm mạnh nhất trên cả 5 file, tuyệt đối fail-closed (`None`) khi mẫu số bằng 0 hoặc thiếu dữ liệu thô cho phân vị. - **Bản vá Hợp nhất (Unified Diff — V382):** ```diff --- a/scripts/gpu/dual_.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C13 — Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_v67.py` khi `static_raw_count == 0

- **Trạng thái V385:** PARTIAL_OR_CONTESTED; SHARED_CORE, mức HIGH.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py:64-74.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Thiếu chia chuẩn hóa UQ8.8 (`/ 256.0`) và suy giảm `exp(-eta * age)` trong `mission_v288.py` và `mac_v67.py` khi `static_raw_count == 0.
- **Phương án ghi trong ZIP V382 (True):** - **Bản vá Hợp nhất (Unified Diff — V382):** [code diff in original V382 ZIP] - **Bất biến nghiệm thu:** Lưu `ledger_pos = 256` (= 1.0 ở UQ8.8) với `static_raw_count=0, eta=0.0` cho đúng $m_T = m_f$ (thay vì $1 - (1-m_f)^{256} \approx 1.0$). ---.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Requires reproducible failure & independent CPU regression for this exact claim; the V382 fix is a proposal, not proof that it is correct for V385. Preserve frozen source/parity and avoid untested algorithm changes..

## V382-V5-C20 — Sai lệch CPU vs GPU ở lớp MAC / PHY / Ledger / Delivery (nhánh Legacy)

- **Trạng thái V385:** NOT_INDEPENDENTLY_VERIFIED; LEGACY, mức MEDIUM.
- **Vị trí mã nguồn báo cáo:** - `research/zhang_xue/src/zhang_xue/communication/channel.py:94-112, 169-171.
- **Nguyên nhân cáo buộc V382 / điều đã biết:** Sai lệch CPU vs GPU ở lớp MAC / PHY / Ledger / Delivery (nhánh Legacy).
- **Phương án ghi trong ZIP V382 (True):** ### `V382-V5-C20` — Sai lệch đồng bộ CPU vs. GPU trên MAC/PHY, Scheduler, Ledger, Delivery và Configuration - **Mức độ:** MEDIUM | **Reachability:** `LEGACY` | **V382 Status:** `OPEN_UNFIXED_FROM_V379` | **Wave:** `Wave 2 (P2)` - **Files:** `communication/channel.py:94-112, 169-171`, `communication/scheduler.py:232-238, 253-257`, `communication/ledger.py:109-126`, `communication/delivery.py:117-138`, `environment/configuration.py:276, 286` - **So sánh Fix Architect A vs. Fix Architect B:** - *Điểm đồng thuận:* Cả hai đồng bộ đủ 5 điểm lệch: (1) `channel.py` thêm `capture_mode="strongest"` và tính nhiễu theo tỷ lệ thời gian chồng lấn $\sum_{k \neq i} P_k \frac{\text{overlap}(i,k)}{T_i}$; (2) `scheduler.py` đồng bộ điều kiện hủy `retry >= max_retries` và requeue khi mất tuyến `next_hop < 0`; (3) `ledger.py` quét toàn bộ `(origin, cell)` theo khóa ưu tiên `(novelty, freshness, cell_id)` với cửa sổ `W > 1`; (4) `delivery.py:125` bỏ ép `eta = 0.0` cho `zhang_max`; (5) `configuration.py` mở rộng `mac_queue_capacity <= 1024` và chấp nhận `co.
- **Đã áp dụng hay không:** No V385 patch independently proved; retain previous verdict..
- **Bằng chứng hoặc phép thử còn thiếu:** No isolated V385 RED/GREEN performed..
- **Lý do chưa đóng:** Legacy/optional branch is not the active Neighbor82 world. Unverified patch could break frozen upstream/parity baselines; requires dedicated RED/GREEN..
