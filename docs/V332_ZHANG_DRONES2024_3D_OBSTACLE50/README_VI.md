# V332 - Obstacle observation 3 gia tri theo Zhang, *Drones* 2024

## 1. Nguon goc va pham vi

**Paper goc (trong project):** Boquan Zhang et al., *Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps*, **IEEE Transactions on Intelligent Vehicles**, 9(2), 2024; DOI: https://doi.org/10.1109/TIV.2024.3352581. Equation (26), trang IEEE 3833, nhan DS belief cell hien tai, vi tri/van toc UAV, vi tri tuong doi cac UAV khac, vi tri tuong doi tam cac no-fly zone da phat hien, va gia tri padding khi chua phat hien. UAV chuyen dong lien tuc theo `(x,y)`; khong train altitude `z`.

**Paper bo sung (cung tac gia Boquan Zhang):** Boquan Zhang et al., *Multiple Unmanned Aerial Vehicle (multi-UAV) Reconnaissance and Search with Limited Communication Range Using Semantic Episodic Memory in Reinforcement Learning*, **Drones** 8(8):393 (2024), DOI: https://doi.org/10.3390/drones8080393. Section 4.2, Eq. (18)-(22): moi UAV/obstacle duoc mo ta boi **ba gia tri `(distance, relative x, relative y)`**, ngoai circular FoV thi padding bang 0. Paper dung **8 action luoi roi rac**, belief F/U cua 8 o xung quanh va MARL/CNN-SEMU; khong phai MATD3.

**V332 la phep chuyen giao schema observation**, KHONG phai tai hien toan bo Zhang Drones 2024. Van giu baseline MATD3 lien tuc XY (2 action) cua project, 6 UAV cao co dinh 50m, 10 building hinh chu nhat cao 110m, 15 target, 3 blackout, DS 20x20, UavNetSim pinned A2A+DSDV+HELLO 90B, MAC/PHY/ACK, no safety shield va reward Zhang V288. V331 duoc giu nguyen de ablation.

## 2. So chieu va y nghia

| Thanh phan Actor | V331 | V332 |
| --- | ---: | ---: |
| 14 features own/GCS/routing | 14D | 14D |
| 2 DS masses `F,U` native cell | 2D | 2D |
| GCS distance scalar | 1D | 1D |
| Obstacle | 20 x 2 = 40D | **10 x 3 = 30D** |
| 3 network route-mask | 3D | 3D |
| **Actor** | **60D** | **50D** |
| **Centralized joint observation 6 UAV** | **360D** | **300D** |

Ba gia tri cua moi building `k` (chuan hoa bang map 1000 m):

```
d_k  = hypot(max(abs(x - bx) - half_width, 0),
             max(abs(y - by) - half_length, 0)) / 1000
rx_k = (x - bx) / 1000
ry_k = (y - by) / 1000
feature_k = [d_k, rx_k, ry_k]
```

- `d_k`: khoang cach **den bien gan nhat cua building hinh chu nhat**; khi UAV nam ben trong building, `d_k=0` (khong phai signed distance).
- `rx_k,ry_k`: toa do tam building **tru** tu toa do UAV (`uav - center`), giu chieu cua Eq.(26) Zhang T-IV.
- Neu `d_k<=50m` thi building duoc phat hien. Day la gia dinh circular FoV giao voi **footprint**, khong phai angle-wedge 90 do cua camera ngang, va khong co occlusion/line-of-sight.
- Sort increasing squared distance **toi tam** (tie-break: scene index), chen vao 10 slot. Slot chua phat hien = `[0,0,0]` dung quy uoc padding cua Zhang *Drones*.
- **Ky thuat quan trong:** `[0,0,0]` cung co the la building duoc phat hien khi UAV nam dung tam building. Encoder khong duoc tu dong ket luan day la "khong thay". Khong them `seen` vi se thay doi ba gia tri cua paper.
- **Dieu kien FoV ap dung chung ca ba dac trung (duoc kiem chung bang tests):**
  - Khoang cach rectangle-to-UAV footprint `> 50m` => `(d,dx,dy)=(0,0,0)`.
  - Khoang cach `<= 50m` => `(d,dx,dy)` duoc cap nhat tu vi tri hien tai; **khong phai** gia tri toa do toan cuc luon luon co san cho Actor.
  - UAV roi FoV => ba gia tri duoc reset ve 0 tai lan lay observation tiep theo; **khong luu** gia tri vua thay. Scratch duoc reset moi lan tinh observation, khong rò thông tin giua UAV/worlds.
  - Dieu kien nhan biet building la **giao nhau voi footprint** (vuong chu nhat), chu khong phai tam building phai nam trong 50m. Day la mo rong V332, khong tu nhan la chinh xac paper Zhang.
  - `tests/test_v332_zhang3_obstacle50_cpu.py` co kiem thu tai 51m -> 50m -> 30m -> 51m, va kiem thu hai UAV/hai worlds rieng biet.
- **Gioi han nghien cuu:** moi khi giao FoV, kernel su dung tam that cua building de tao relative center (ideal semantic recognition); khong mo phong camera suy luan tam, khong ray tracing, khong luu lai vi tri building sau khi roi FoV. Nho noi ro "Zhang-inspired representation with rectangular-footprint distance adaptation" trong bai bao.
- **Gioi han dong hoc:** vmax=50m/s, amax=10m/s², range obstacle=50m; braking distance ly tuong o vmax la 125m. Observation 50D khong bao dam tranh va cham an toan khi phat hien muon.

## 3. Files va scientific identity

- `research/zhang_xue/src/zhang_xue/gpu/zhang_obstacle3_v332.py`: Warp kernel `obstacle3_from_world_v332()`.
- `research/zhang_xue/src/zhang_xue/learners/actor_adapter.py`: `zhang_obstacle3_50`, CPU NumPy / Torch, validation.
- `scripts/gpu/run_v81_real_rollout.py` va `scripts/gpu/episode_metrics_v87.py`: doan TRAIN va EVAL su dung cung schema/nguon sensor.
- `uav_network/algorithms/baselines/benchmarl_matd3_zhang3_v332.py`: class `BenchMARLMATD3Zhang3V332`, obs50/critic300 va checkpoint format moi; matd3 algorithm unchanged.
- `scripts/gpu/train_fullflow_v332.py`: mot frozen trainer `--canonical-v332` (khong chen sua V331); `scripts/gpu/audit_v332_obstacle50_cpu.py`: CPU smoke.
- `research/zhang_xue/configs/production_uavnetsim_a2a_dsdv_v332_zhang3.yaml`: copy **cong thuc physical scenario** V331; source hash version-specific.

## 4. Bang chung kiem tra CPU (2026-12-08)

Interpreter tren Sandbox host: `/home/aduy/miniconda3/bin/python`, `PYTHONPATH=research/zhang_xue/src:.`

- `pytest tests/test_v332_zhang3_obstacle50_cpu.py`: 10 PASS (schema 50D, Torch-NumPy parity, fail-closed invalid values, random rectangle geometry against NumPy oracle, full-zero centered obstacle, held-out 2 worlds x 5 steps).
- `pytest tests/test_v332_zhang3_obstacle50_cpu.py tests/test_v331_hello90_actor60_cpu.py tests/test_v287_zhang_eq26_footprint.py tests/test_v286_zhang_eq26_obstacles.py tests/test_v285_zhang_building_fov.py tests/test_v295_benchmarl_matd3_reference.py tests/test_v327_hello_telemetry_actor_ablation.py tests/test_v324_source_phy_ack_capacity.py tests/test_v325_source_network_components.py tests/test_v326_network_source_layout_accounting.py`: **58 PASS, 8 SKIP** sau khi them held-out test.
- `python scripts/gpu/audit_v332_obstacle50_cpu.py --envs 64 --steps 5 --output /tmp/v332_cpu_e64s5.json`: 320 transitions, 4 MATD3 optimizer updates, integration PASS.
- `python scripts/gpu/audit_v332_obstacle50_cpu.py --envs 1024 --steps 5 --output /tmp/v332_cpu_e1024s5.json`: **5120 transitions, 5 MATD3 optimizer updates, `integration_pass=true`, overflow checks complete**.
- Direct CPU parameter comparison V331 vs V332 returned **identical physical GPUWorldV80Params**, no modification to existing networking, UAV altitude, action, or reward.

**UNPROVEN:** khong co run CUDA trong V332, khong 20,000 episodes, khong multi-seed trained reward/collision ablation, khong dam bao full PHY/MAC/DSDV event parity voi UavNetSim SimPy; cac PASS tren la CPU smoke/targeted tests, KHONG chung minh policy da hoc ne obstacle hay source-perfect equivalence.

Lenh training khi co CUDA:

```bash
/home/aduy/miniconda3/bin/python scripts/gpu/train_fullflow_v332.py --dry-run --output /tmp/v332_dry_run.json
/home/aduy/miniconda3/bin/python scripts/gpu/train_fullflow_v332.py --smoke --output /tmp/v332_cuda_smoke.json
```

Khong tu chay GPU chi phi, Kaggle hay full training khi chua duoc yeu cau.
