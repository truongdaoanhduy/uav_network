# Kiểm toán reward theo toàn bộ paper Zhang 2024 và GPU V288/V289

**Nguồn chính:** Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, IEEE TIV 9(2), 3827–3842 (2024), https://doi.org/10.1109/TIV.2024.3352581. Kiểm tra trực tiếp **bản PDF 16 trang do người dùng cung cấp**, theo số trang in của IEEE. Không đăng lại file PDF/ảnh IEEE lên GitHub.

## Các hình liên quan: ĐỪNG nhầm uncertainty với reward

- **Fig. 12, trang 3840**: hai đồ thị (a) uncertainty và (b) số target tìm được **trong MỘT episode**, theo 50 steps. DCDDPG uncertainty khoảng 100 → 16/17; APF còn ~27; ε-greedy ~30. Target DCDDPG ~3,2/6 ở step50, APF ~2,4, ε-greedy ~2,2/6. Đây là **biểu diễn hiệu quả sau đào tạo**, không phải reward hội tụ trong training.
- **Fig. 13, trang 3840**: uncertainty và targets found khi số UAV từ 3 tới 7; không phải return.
- **Fig. 7(c), trang 3837**, **Fig. 10(a), trang 3839**: mới là **episode reward khi huấn luyện**. Fig10(a) trục x `Episode (×10^4)`: 3,0 là 30.000 episodes; DCDDPG hội tụ xấp xỉ **2.200–2.400 mỗi episode**. Fig7(c) có reward âm cỡ −2.000 ở giai đoạn đầu rồi tăng qua 0 đến +~2.000–2.300; số min tuyệt đối không được công bố. Tránh mô tả trị số đọc từ hình là đo chính xác.
- **Fig. 11(a,b), trang 3839**: thí nghiệm lớn hơn 8 UAV/15×15/10 targets và 12 UAV/20×20/20 targets có mức episode reward trung bình xấp xỉ +4.000 và +5.000–6.000 tại cuối training. **Không có ngưỡng reward hội tụ chung cho mọi môi trường**.
- **Table V, trang 3838:** `Max episode reward` theo 10 trial×30k episode: DCDDPG **2435,22 ± 53,41**; MADDPG **2120,17 ± 65,88**; DDPG **2243,63 ± 72,44**; MATD3 **2244,32 ± 113,42**; DE-MADDPG **2073,14 ± 136,08**. Đây là cực đại episode trung bình và std, **không phải giá trị hội tụ trung bình**.

## Đọc kỹ reward (trang 3833) và trọng số đã tuning (3836–3837)

- Eq. (27) cognitive: `r1 = omega1 * sum_cells [mU(t-1) - mU(t)]`.
- Eq. (28) target: `r2 = omega2 * number_of_cells_crossing_mF_threshold_upwards`.
- Eq. (29)–(31) collision: `r3 = omega3 * (-I_enter_NFZ - I_unsafe_UAV_distance)` theo indicator của mỗi UAV/khả năng vi phạm, không chỉ số lượng cặp có va chạm trong cả đội.
- Eq. (32) out-of-AoI: `r4=-omega4` khi UAV ra khỏi khu vực tìm kiếm.
- Eq. (33): `r = r1+r2+r3+r4`.
- **Fig7 / TableII:** `omega1=30, omega2=10, omega3=30, omega4=20` đã được Zhang chọn qua sensitivity experiments. **V288/V289 dùng đúng hệ số**; bug nằm ở **ngữ nghĩa và quy mô reward cùng bài toán**, không phải sai số hệ số.
- **TableII:** cell 50m, vmax 50m/s, dsafe 50m, NFZ radius50m, tau0.95, mf=me0.8, minibatch1024, learning rate0.01, discount0.95. Thí nghiệm chính 4 UAV, 6 target, 10×10, **max 50 steps/episode** (trang3835). DCDDPG có centralized và local critics, tham số α tối ưu0.7 qua Fig9 (trang3838). Trình bày kết quả reward sử dụng 30.000 episodes (trang3838–3840).

### Sanity-check Fig12 → Fig10 bằng công thức

Với 100 cell, mỗi mU ban đầu1, nếu cuối Fig12 còn ≈16 thì tổng cognitive reward chưa discount xấp xỉ `30*(100-16)=2520`. Target reward có thể thêm vài chục, rồi trừ phạt. Điều này **tương thích về bậc độ lớn** với episode reward +2.2k...+2.4k của Fig10/TableV. Không tính chúng thành một episode giống nhau: Fig12 là episode sau training còn TableV là reward cực đại trên nhiều runs.

## Mô hình V288/V289: phần giống và khác có tác động lớn

| Thành phần | Zhang | V288/V289 |
|---|---|---|
| Episode horizon | 50 | **1000** (gấp20 lần) |
| Map / UAV / targets | 10×10 / 4 / 6 | **20×20 / 6 / 40** |
| Action | XY lực, max speed50 | XY lực, max speed15, No Shield |
| Spawn | Các vị trí phân tán trong AoI | gần GCS (0,0), trong 150m góc bản đồ; GPU kiểm tra 1024 env có **0 cặp <50m tại spawn** |
| Reward r1/r2 | DS uncertainty delta + mF crossing | Có; SUM 400 cells của all-self-ledger team, ngưỡng0.90 thay vì0.95 |
| Reward r3 | Binary indicator per UAV for unsafe/entry | SUM entry UAV, và **+2 cho mỗi cặp UAV quá gần** (`zhang_no_shield_v284.py`) rồi phát reward chung cho 6 agents |
| Reward r4 | -20 khi UAV ngoài AoI | -20 cho *mỗi UAV ngoài AoI ở mỗi tick*, vẫn di chuyển không terminal/shield |
| Extra reward | Eq27..33 | Có **GCS target delivery, AoI, false positive, airtime** ngoài Eq33 |
| Algorithm | DCDDPG: centralized + local critic của mỗi UAV, replay chứa rewards `r1...rN` | MATD3: twin **centralized** critics, **shared 1 reward scalar/team** cho cả 6; learned comm head |
| DS/network | Zhang fusion max và thông tin chung | evidence sum và radio, 7 blackout; reward DS lấy trực tiếp self evidence toàn đội nên không giới hạn bởi network throughput |
| Training | 30.000 episodes | 1.024 completed episodes, seed44, 3.988 updates (không đủ kết luận hội tụ) |

**Ngữ nghĩa per-agent là khác biệt thật:** trang3834 paper ghi replay `D=(o,o',a1...aN,r1...rN)`, critic mỗi agent có reward riêng `r_i`. Code MATD3 V289 nhận `rew.reshape(-1)` dùng y = `rew + γ * ...` cho mọi critic. Không thể gọi là reward per-agent theo Zhang.

## GPU thực tế và các thành phần reward, trung bình một episode 1000 bước

Nguồn JSON gốc: `docs/V289_ZHANG_ACTOR_HIDDEN_BN/v289_bn_e1024_s1000_fp32_u4.json`, `docs/V288_ZHANG_REWARD_ANALOG/v288_e1024_s1000_fp32_u4_h1000.json`. Dữ liệu tổng hợp và SHA kiểm soát ở `zhang_reward_scale_audit_20261206.json`.

| Reward | V288 NoBN | V289 HiddenBN |
|---|---:|---:|
| Eq27 giảm uncertainty | +3220,70 | **+2575,22** |
| Eq28 mF crossing | +136,54 | **+106,35** |
| Phạt vào building | -1467,42 | **-1212,01** |
| Phạt UAV quá gần | -3306,50 | **-2496,45** |
| **Phạt ngoài AoI** | **-113128,0** | **-113502,25** |
| Return mean training | -114542,48 | **-114315,33** |
| Return mean held-out 32 ep | -113950,88 | **-115887,62** |

Cấu trúc **6 UAV × -20 × 1.000 steps = -120.000** khi cả 6 liên tục ra biên. Trong V289, 5.811.315 / 6.144.000 UAV×step (~94,6%) bị ghi ngoài AoI. Trong khi cognitive reward +2.575/episode tương ứng tổng uncertainty giảm chỉ ~85,84 trên 400 cells: mean U cuối **314,16/400 = 78,54%**, rất xa Fig12 Zhang ~16/100, dù kịch bản không cùng điều kiện để so sánh định lượng trực tiếp.

V289 BatchNorm giảm pre-tanh nhưng saturation cuối train vẫn 98,29%, held-out full40 success=0%. Khi out-of-AoI kéo dài, reward gần như **-120/bước/env**, Critic ít tín hiệu phục hồi. Đây là mô hình reward/state khó học, không chứng minh chỉ cần đổi ω4 là sẽ sửa.

## Các điểm cần cải thiện, KHÔNG sửa ngầm baseline V289

1. **Trước tiên làm đúng ngữ nghĩa Eq29–31:** tạo một arm riêng dùng `I_agent_unsafe = 1 nếu agent có ≥1 neighbor <50m`, thay vì `2× số cặp`. Ví dụ 3 UAV cùng quá gần: hiện `2×3×30=180` penalty; indicator mỗi agent `3×30=90`. Đồng thời log `num_pairs` và `num_unsafe_agents` riêng để không thay đổi định nghĩa trong các benchmark cũ.
2. **Khắc phục OOB reward trap mà KHÔNG bật Safety Shield:** giữ V289 penalty-only làm control; arm ablation mới thử (A) terminal-on-OOB + -20 terminal cost (không project action), (B) penalty-only + **distance-to-boundary potential shaping** chuẩn gamma, (C) cả hai. Dùng seed/hyperparams parity, không tuyên bố đây là Zhang Eq32 nguyên gốc. Việc tùy tiện hạ ω4 từ20 xuống1 để có return dương có thể khuyến khích UAV ra biên nhiều hơn; không nên làm.
3. **Tách reward per-agent hoặc credit assignment:** nếu mục tiêu truly Zhang-like, chỉnh replay `r_i` và critic loss theo agent i; cần phiên bản nghiên cứu mới vì thay cấu trúc MDP, không thể vá bằng tăng tổng thưởng team.
4. **Điều chỉnh thang phần thưởng có kiểm soát:** ghi `r1/r2/r3/r4/GCS` theo mỗi step và mỗi episode trước/sau. Có thể thử *scale đồng đều tất cả* reward (vd /100) để giảm TD target/critic blow-up **mà không tự đổi tỷ lệ các thành phần**, nhưng không gọi đây là giải pháp OOB hay hội tụ đã chứng minh. Nếu thay riêng weight, tìm bằng ablation chứ không dùng reward max của paper làm target.
5. **Theo dõi thước đo giống Fig12:** `100×mean mU` của tất cả cells, targets discovered by UAV, targets confirmed at GCS (tách riêng), out-of-AoI fraction, coverage, collision per-agent/pair, return, pre-tanh saturation. Normalize U theo số cells để so bản đồ 10x10 và 20x20. Giữ heldout seeds riêng.
6. **Train dài sau khi reward/environment ổn định:** ít nhất test một episode horizon1000 + training nhiều seeds, không gọi 1.024 episodes là hội tụ 30.000 episodes như Zhang. Thử full 20k khi causal OOB ablation đủ rõ.

**Trạng thái báo cáo:** Research/audit only, *chưa thay code reward V289*, vì một thay đổi reward trực tiếp sẽ phá tính đối chứng NoBN/HiddenBN và phải kiểm thử bằng phiên bản riêng. Bản V289 đã đồng bộ GitHub vẫn là nguồn chuẩn cho dữ liệu đã công bố trong repo.
