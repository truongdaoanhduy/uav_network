# V395: Kiem chung va sua B-01/E-01, B-03/E-03 (CPU-first)

Ngay: 2026-12-13. Source parent: `ba22e593abfbf9821498954cce5c037e1492775c`.
Ban lam viec: `fix/v395-audit-cpu-correctness-20261212`, KHONG ghi de V395 goc.

## 0. Ket luan / Scope

- Co 4 **issue ID** B-01, E-01, B-03, E-03 nhung chi **2 nguyen nhan goc**.
- B-01/E-01: CONFIRMED tren V395 Neighbor82. Truoc sua: `enforce_xue_blackout_c3_v395=True` lam cognition V288 tinh tren GCS, `zhang_oracle` cong chung tang GCS 30*deltaU+2*deltaU, `gcs_delivered` tru ca khoan discovery tu GCS. Sau sua: local cognition rieng, GCS verification/discovery rieng, `gcs_delivered` giu khoan discovery GCS 10. C3 V395 giu ON.
- B-03/E-03: CONFIRMED. Truoc sua: V79 `w_aoi=6`, `r_fp=12.5`, `fp_hold=0.10` van tac dong reward du `r_tp=0`. Sau sua: ZERO trong V395 Neighbor82; van cap nhat `gcs_tp/gcs_fp` cho KPI. DSDV90/110 legacy behavior giu nguyen.
- Giu nguyen: `ds_aoi_eta=0.0`, static evidence `raw_u16_count`, 3 learned power HELLO/DATA/ACK 0.025--0.1W, canonical MATD3/MASAC, architecture 91D/5D/8 choices.
- KHONG thay doi blackouts, radio network, them AoI per-sample reward, hoac thay doi Omega1=30/Omega2=10.

## 1. Root-cause trace trong code

1. `scripts/gpu/one_hop_world_v365.py::make_one_hop_world_v365` tao V395 tu `make_world_params` legacy, chi set `r_tp=0.0` truoc sua. Ba weight V79 ke thua defaults.
2. `research/zhang_xue/src/zhang_xue/gpu/kernels/mission_v79_kernels.py::_reward_v79` cap nhat GCS TP/FP va cong `w_aoi*exp(-delay/t_ref)` / tru `r_fp`, `fp_hold` vao mission reward.
3. `research/zhang_xue/src/zhang_xue/gpu/mission_v288.py::_compute_zhang_reward_v288` truoc sua chon GCS DS khi C3 on cho ca reward cognition va discovery. Truong hop local only: cognition=0; co GCS evidence: cognition=30, discovery=10.
4. `scripts/gpu/gcs_information_gain_v387.py::gcs_information_gain_v387` cho gain tu GCS high watermark.
5. `scripts/gpu/one_hop_reward_v393.py::compose_information_reward_v393`: `zhang_oracle` giu toan bo V288 +2*GCS gain (tu hai thanh phan cung GCS); `gcs_delivered` tru ca oracle cognition/discovery. Boi vay cong them +2 vao +30 tren cung GCS deltaU va lam mat discovery trong delivery mode.
6. `baselines_clean/unified_e2e_train_eval_2xt4.py::WarpOneHopZeroSyncAdapter` gop reward da sua va ghi vao replay; `baselines_clean/fast_train_eval_2xt4.py` va `scripts/gpu/train_one_hop_power_v365.py` duoc wire tham so C3 discovery de dong bo.

## 2. Bang RED/GREEN

| Test | Baseline V395 RED | Revised V395 GREEN |
|---|---|---|
| Local evidence truoc GCS | C3 -> cognition 0 | local U drop -> cognition 30; discovery GCS 0 |
| GCS receives target | cognition GCS +30 va discovery +10 | cognition da tinh o local tick; GCS discovery +10 |
| `gcs_delivered_v393` | drop ca discovery +10 | giu discovery +10, van bo local cognition |
| V79 true-positive case | V79 delivered +5.8033 diem thuong (khong phai joules) | V79 delivered=0, V288 GCS discovery +10 |
| V79 false-positive case | -12.5 FP va -0.1 hold | 0 FP reward/penalty, KPI gcs_fp=1 |
| Factory 82B Neighbor82 | r_tp=0, w_aoi=6, r_fp=12.5, fp_hold=.1 | r_tp=w_aoi=r_fp=fp_hold=0; guard fail closed |

**Luu y quan trong:** 30*deltaU+2*deltaU=32*deltaU la HAI he so cong vao cung mot delta GCS; KHONG phai phep nhan 32 lan 1 reward. Sau sua, 30*deltaU_LOCAL va 2*deltaU_GCS van la hai muc tieu shaping khac nhau, do cho nguoi dung chon reward objective; `zhang_oracle_v392` KHONG la reward Zhang paper NGUYEN BAN 100% vi van co bonus +2 GCS.

## 3. Test da chay / Bang chung

- V395 reward test new `tests/test_v395_reward_b01_b03_repair.py`: **6 FAIL** truoc patch; sau patch **7 PASS** (bo sung adapter reward end-to-end).
- Sau khi phat hien regression model legacy khac (test V386), han che patch vao Neighbor82 V395: 28 PASS tests scope; broad reward **70 PASS, 6 SKIP**.
- CPU full selected tests: **148 PASS, 6 SKIP, 1 FAIL**. FAIL D-01 `test_in_flight_dsdv_route_change_cannot_relay_to_unselected_middle_uav` (historical already failing before reward patch), khong lien quan reward; DA GHI RO la con mo.
- CPU extended replay/optimizer: **18 PASS**.
- Real Warp CPU train smoke: MATD3 va MASAC, tung learner 8 outer steps * 2 envs, 6 updates, eval 2 envs, cho hai modes (`zhang_oracle_v392` va `gcs_delivered_v393`): **4/4 process EXIT 0**. Eval ngan khong phai chung minh hoi tu; co lan matured PDR=null vi khong co mau du PDR.
- GPU Clore tool: `UNAVAILABLE` (server connection failed). KHONG CO CUDA validation hay FP32 CPU/GPU parity.

## 4. Tien trinh/phan loai audit

Trong 72 issue IDs: **11 FIXED_CPU_TESTED (7 independent causes)**, **1 patched/GPU unchecked**, **1 RED/fix still open (D-01)**, **6 not-defect/not-applicable**, **12 not-active/ablation unverified**, **41 still open/unverified**. So 11 includes 4 new issue IDs from 2 causes and old 7 issue IDs from 5 causes. Khong duoc goi la 'da fix het 72'.

## 5. Lua chon khoa hoc / han che

- Bao cao ZIP co cac phuong an B-01 (tach cognition local & discovery GCS) va E-01 (tat C3 toan cuc); **khong copy blindly**. Chon B-01 split su dung chung data kernel, giu C3 V395 de khong local-only verification trong blackout; han che patch vao Neighbor82 de giu DSDV legacy.
- Xue (2026) quy dinh verification tren shared map neu UAV ngoai blocked zone, voi hai nguong pi1 >= sigma1 va piU <= sigmaU. C3 hien tai V395 la GOP **nhan GCS va threshold 0.95**; KHONG khang dinh no tai hien day du paper precondition/neighborhood/ceiling. Hao AoI per-sample Xue duoc user chu dong tat eta=0.
- Xue article: https://doi.org/10.3390/electronics15091875
- **Zhang 2024 goc nguoi dung da cung cap**: Boquan Zhang et al., "Enhancing Multi-UAV Reconnaissance and Search Through Double Critic DDPG With Belief Probability Maps", IEEE Transactions on Intelligent Vehicles 9(2), 2024, DOI: https://doi.org/10.1109/TIV.2024.3352581. Dung cac so Eq (27) cognition (omega1*sum delta U), Eq (28) discovery (omega2 * upward threshold crossing), Eq (29)-(32) safety; Eq (33) total reward. PDF goc da doi chieu, khac voi bai MDPI 2024 duoc tra cuu nham truoc do. Original paper assumes team reward/global belief share, con V395 Neighbor82 C3 la research extension voi GCS delivery nen khong phai exact Zhang reproduction.
- **Xue 2026**: Eq (11) verification requires BOTH belief(F) >= 0.80 AND uncertainty <=0.20 plus UAV non-blocked and target in coverage. C3 V395 currently checks receiving GCS ledger and confirm_th=0.95 / ceiling=1.0. This is NOT full equivalence to Xue verification; we keep its existing user-defined V395 adaptation intact. Xue also has global evidence freshness weighting user disabled (eta=0), which is a conscious design deviation.
- The GCS information-gain shaping bonus +2 remains on `zhang_oracle_v392`, hence that reward is Zhang-like PLUS network shaping, not pure Zhang Eq(33).
- Khi thay reward function, KHONG so sanh true reward/train curves hay dung checkpoint cu de claim improved convergence; phai retrain canonical baselines tren cung reward, seed, config. GCS high-watermark +2 la chinh sach shaping duoc giu lai va can ablation rieng neu muon 'pure Zhang'.
- Khi co Clore GPU, can kernel compile CUDA, parity CPU-GPU reward ledger, stress Warp multi-env, throughput, eval long horizon.

## 6. Runbook

```bash
cd source
export PYTHONPATH="$PWD:$PWD/research/zhang_xue/src"
python -m pytest -q tests/test_v395_reward_b01_b03_repair.py tests/test_v393_reward_rootcause.py tests/test_v394_domain2_delivery.py tests/test_v386_w5_uq88_count_reward.py
python baselines_clean/unified_e2e_train_eval_2xt4.py --algo matd3 --mode single_gpu --device cpu --use-warp-world --num-envs 2 --outer-steps 8 --horizon 12 --replay-steps-per-env 16 --boundary-capacity 16 --batch-size 4 --warmup-outer-steps 2 --utd 1 --eval-envs 2 --eval-horizon 12 --eval-interval 8 --reward-mode gcs_delivered_v393
```
