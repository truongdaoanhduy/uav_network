# V217 — MATD3/MASAC action-gradient và gia tốc/Safety Shield: báo cáo GPU thực

Ngày 02/12/2026. Nhánh nghiên cứu riêng tách V216 f05c9e71213d26d5b5661fdf170f826b4821da0f. **Không thay thuật toán, reward hoặc kịch bản V157 gốc.**

## 1. Nền tảng nghiên cứu & phương pháp

- Fujimoto et al., ICML 2018, Addressing Function Approximation Error in Actor-Critic Methods: https://proceedings.mlr.press/v80/fujimoto18a.html — mã gốc TD3 https://github.com/sfujim/TD3 . Không bổ sung objective vào TD3.
- D'Oro & Jaśkowski, NeurIPS 2020, How to Learn a Useful Critic? MAGE: https://proceedings.neurips.cc/paper/2020/hash/03255088ed63354a54e0e5ed957e9008-Abstract.html — động lực kiểm tra chất lượng action gradient của Q, không triển khai thuật toán MAGE.
- Markgraf et al., TMLR 2026, Safe RL Using Action Projection: https://mlanthology.org/tmlr/2026/markgraf2026tmlr-safe/ — phân biệt SE-RL và SP-RL, action aliasing. Không nhầm SP-RL Penalty Critic với cách chữa SE-RL đã kiểm chứng.
- Số đo dưới đây được tạo bởi source Warp V157 và actor/critic MATD3/MASAC thật, không suy diễn từ paper.

**Original SHA**: canonical_continuous.py = b2aa899fc393822193358f37e1bc946eae1403884b69fa2566ea3020fa600135. Scenario V157 YAML = 8ff48fc756b31a5c64ff5145858123d47cada0d2ed4b1edd18b3829ba5250530. Toàn bộ FP32, E1024/B2048/U4, lr actor/critic 3e-4, MATD3 policy_delay=2, seed44, replay CUDA FP32, action XY 2 chiều.

## 2. Cơ chế vật lý trong source: THREE ACTION LAYERS

Tại research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v80_shield.py:
1. Mode gốc của _decode_disk_v215: d(a) = a / max(1, ||a||_2), a nằm trong hình vuông [-1,1]^2. Chiếu ra đĩa đơn vị, nén toàn bộ các action trên cùng tia ngoài r=1 thành một lệnh.
2. _candidate_v80 đưa v_cmd=15*d(a) rồi _clamp_vel_v80 hạn chế ||v_cmd−v_prev|| thay đổi tối đa a_max*dt = 5m/s, giới hạn tốc độ tối đa 15m/s. Đây là lớp khác với đĩa đơn vị.
3. _move_v80 66 candidate, 3-sweep phối hợp và safety backup V96, tạo v_safe. Không bị tắt trong thí nghiệm.

**Tại v_prev=0 và dt=1s**, tốc độ ứng viên sau gia tốc là min(15*min(r,1), 5), r=||a||. Tất cả các action cùng hướng có r≥1/3 tạo ra cùng vận tốc 5m/s, dù r vẫn tăng tới biên hình vuông. Hướng action vẫn có tác dụng. Diện tích hình vuông bên ngoài đĩa bán kính 1/3 chiếm 1−π/36 = **91.273%**; đây là KẾT QUẢ HÌNH HỌC tại zero velocity, **không phải** tỷ lệ action mà policy thật sự chọn.

### Đối chứng RTX3060: 16 thế giới, 9 cặp action, 3 loại lịch sử giống nhau

- (.8,.8) vs (1.,1.): command 0m/s khác nhau, candidate, v_safe, reward giống hệt trong tất cả 3 trạng thái trước.
- (.25,.25) vs (.5,.5.): cả hai INSIDE disk, nominal v_cmd khác **5.3033m/s**, nhưng tại reset v_prev=0, cả hai bị giới hạn thành cùng candidate và cùng v_safe. Lớp alias này do gia tốc **không do disk projection**.
- Các cặp sau 10 và 45 steps không còn đồng nhất mọi nơi (v_prev thay đổi), nên không thể nói 91.27% diện tích flat trong mọi thời điểm.
- Chỉ riêng safety shield: sau 10 bước có một witness 2/96 UAV-world (2.083%) và sau 45 bước witness khác 1/96 (1.042%), candidate khác nhưng v_safe giống nhau. Không suy rộng đây là tần suất thật của shield-only alias.
- Positive control (.05,.05) vs (.12,.12) có candidate khác và đầu ra khác.

### Counterfactual 12 bước liên tục sau thay action đầu

Ở 16 worlds, seed44, action sau bước đầu bằng nhau, theo dõi tất cả 12 bước:
- (.8,.8) vs (1,1): vị trí, observation, route mask, reward và discounted return **chênh đúng 0**.
- (.25,.25) vs (.5,.5) ở trạng thái đầu: cũng **chênh đúng 0**.
- (.05,.05) vs (.12,.12) (positive control): max discounted return khác 1.356, vị trí khác tối đa 7.924m.

Bằng chứng: REAL_GPU_PHYSICS_3_STAGE_PAIRED_16W.json và REAL_GPU_12STEP_MATCHED_ACTION_RETURN.json.

## 3. Critic MATD3/MASAC: gradient đúng toán mạng nhưng lệch bất biến vật lý

Trong đúng minibatch replay của learner.update gốc, sau original optimizer update 1,2,8,32,64,128,192,256,448:
- Giữ state và action của 5 UAV khác cố định; đổi action một UAV giữa hai điểm có cùng phép chiếu vật lý ở bốn góc (±.8, ±.8) và (±1, ±1).
- Đo trị tuyệt đối chênh Q1, Q2; gradient xuyên tâm Q1 của mạng; so PyTorch autograd với **sai phân hữu hạn chính mạng Q**, ε=0.001.
- Thử cả on-policy action a và 0.9a khi cả hai vẫn ngoài đĩa đơn vị: raw physical output giống hệt, nhưng Q1 có thể dự đoán khác.
- Không làm backward trên weights, không sample replay mới, không đổi RNG hay update. Cả 3 run V217 đều **byte-identical optimizer/reward JSONL và actor weights step0,100,200** so với control V214/V216.

### Kết quả tại update448, minibatch64 × 6 UAV (trên GPU thật)

| Run | Mean abs ΔQ1 của pair tương đương | Mean abs ∂Q1 xuyên tâm | Autograd vs finite diff MAE | % on-policy radial flat | Mean abs ΔQ1 on-policy |
|---|---:|---:|---:|---:|---:|
| MATD3 vanilla raw | 0.013865 | 0.049016 | 0.0000633 | 100% | 0.011655 |
| MASAC vanilla raw | 0.005237 | 0.018512 | 0.0000753 | 0% | N/A |
| MATD3 opt-in semantic_centered | 0.016245 | 0.057441 | 0.0000481 | 100% | 0.013997 |

**Nghĩa là** PyTorch autograd đang đúng với hàm mạng Critic (FD lệch rất nhỏ). Nhưng hàm Q mạng không bất biến trên action mà decoder/candidate/v_safe thực thi như nhau. Gradient Critic này có thành phần hướng ra ngoài, nơi không còn thêm tốc độ vật lý; actor có thể tối ưu theo tín hiệu sai lệch của critic. Đây là một cơ chế nghi ngờ mạnh, KHÔNG phải chứng minh chắc chắn rằng đây là nguyên nhân duy nhất khiến Tanh Saturation hoặc Return kém.

Trong trường hợp MATD3, q1 null mismatch trung bình tăng từ 0.00038 (update1) lên 0.01386 (update448); lưu ý states replay được lấy mẫu ở hai thời điểm khác nhau, nên không được diễn giải như cùng một cohort cố định. MASAC có mismatch nhỏ hơn và policy chưa ra vùng radial flat (0% trong phép đo). Centering observation không giải quyết mismatch của Q.

Chỉ số FD-vs-autograd trên mạng mạng KHÔNG trực tiếp đo true multi-step ∂Q^π/∂a; oracle nhân quả là sự tương đương vật lý đã kiểm chứng (phần 2).

## 4. Quyết định chính xác

**CONFIRMED**: (1) Nhiều action được thực hiện như nhau vì disk projection, (2) accel clamp bổ sung plateau từ r≥1/3 khi v_prev=0, (3) safety shield đôi khi bổ sung alias, (4) critic Q1/Q2 không bất biến trên những action vật lý tương đương, dù gradient autograd tính đúng với chính critic.

**NOT PROVEN**: duy nhất lỗi Q gradient gây saturation; việc thêm regularizer/layer normalization/đổi lr/mapping bảo đảm Return cao hơn; có một bản vá thuần vanilla đã chữa được. 240 vector steps không phải huấn luyện 20k episode; chưa chạy Val100 mới ở V217 (V216 đã có Val100 scale observation).

**Đề xuất một nhánh ablation V218, chưa đưa vào baseline:** cân nhắc biểu diễn XY dưới dạng relative delta-velocity/acceleration (vì V157 hiện mã hóa action thành desired absolute velocity trước khi clamp), kết hợp mapping một-một vào disk để tránh hai lớp alias đầu khi v_prev=0. Giữ nguyên Safety Shield và MATD3/MASAC vanilla, không thay reward; cần test miền action/khả năng điều khiển, paired Val100 ở T200/T1000 và nhiều training seeds. Đây là **đổi MDP/action semantics** nên tuyệt đối không được nói là baseline V157 gốc.

Không chuyển replay sang executed action khi semantics không khớp, không tắt shield hay phạt "hack" để báo cáo tanh thấp. Benchmark gốc luôn chạy raw.

## 5. Repro và bằng chứng

Vast source: /workspace/uav_v217_action_gradient_accel_shield_20261202
Vast evidence: /workspace/v217_evidence
Kết quả máy đọc: REAL_GPU_V217_SUMMARY.json (tổng hợp 3 trained critics, 27 matched physics pairs và 3 multistep groups).
Source scripts/gpu/v217_physics_three_stage.py, v217_multistep_matched_return.py, v217_critic_null_gradient.py, v217_observe_runner.py, v217_run_critic_gpu.py, v217_summarize_gpu.py.
Test tests/test_v217_critic_shield_physics.py.

Ví dụ:

    cd /workspace/uav_v217_action_gradient_accel_shield_20261202
    source /workspace/.venv-uav-v211/bin/activate
    python -m pip install -r requirements.txt
    python -m pip check
    PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v217_physics_three_stage.py
    PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v217_multistep_matched_return.py
    PYTHONPATH=.:research/zhang_xue/src python scripts/gpu/v217_run_critic_gpu.py --algorithm matd3 --mode raw --out /workspace/v217_evidence/NEW_RAW

**Bối cảnh:** Một AI tự review kèm 95 tests PASS/2 skipped, chạy GPU thật, chứ không có reviewer độc lập. Các evidence được kiểm tra parity với control.
