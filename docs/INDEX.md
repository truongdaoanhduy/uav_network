# Documentation index

**Current source of truth:** [main repository overview](../README.md) (V267 formula-FoV altitude-50m scene + V255 MATD3 hidden-BN) · [V255 GPU audit](v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md).

This index separates *active operating instructions* from historical reports. File names beginning V6–V17x are versioned research evidence; earlier reports are not automatically current.

## Use now

[Repository hygiene / V258 audit](v258_repository_hygiene/MAIN_HYGIENE_AUDIT_VI.md) ·
[Current installation](INSTALL.md) · [Current README](../README.md).

| Document | Why it matters for the current release |
|:--|:--|
| [V271 stochastic SINR, shadowing, multipath CUDA ablation](V271_SINR_SHADOW_MULTIPATH_GPU_TRIAL_VI.md) | Rooftop plus optional shadow/Rician/Rayleigh, 16 paired CUDA oracle trials, actual MAC DATA PDR and E1024 timing; production unchanged |
| [V270 Q1 PHY choice and paired CUDA experiment](V270_PHY_PAPER_GPU_CHOICE_VI.md) | 3 PHY profiles, paired 2-seed GPU trial, same-time GCS delivery and ideal-SNR audit; no learner training |
| [V269 PHY rooftop / provenance DS / blackout pretraining audit](V269_PRETRAIN_PHY_DS_BLACKOUT_REVIEW_VI.md) | Paper-backed recommendations, CPU+CUDA packet tests, experimental PHY sensitivity and no-training preflight |
| [V268 target reachability under 110m roofs and live CUDA oracle](V268_BUILDING110_REACHABILITY_GPU_AUDIT_VI.md) | CPU 256-map clearance sweep, GPU 16-map A* oracle, return-to-GCS paired diagnosis, raw evidence |
| [V267 formula-derived FoV and GPU science audit](V267_FOV_FORMULA_GPU_SCIENCE_AUDIT_VI.md) | Active optical configuration and quantitative geometry/RF evidence |
| [V266 historical altitude-50m / FoV-50m scenario](V266_ALT50_FOV50_SENSOR_SOURCE_AUDIT_VI.md) | Frozen predecessor to V267, static FoV science limits |
| [Historical V254 40-target scenario and GPU verification](v254_40_targets/ACTUAL_GPU_AUDIT_VI.md) | Previous 100m-altitude evidence; not V266 validation |
| [V255 two-hidden-BN architecture](v255_matd3_actor_hidden_bn/README_VI.md) | Exact Actor network, training/inference BN behavior and reproduction |
| [V255 GPU results](v255_matd3_actor_hidden_bn/GPU_TEST_REPORT_VI.md) | Seed 44/45 smoke, saturation and scientific limitations |

### Earlier experiments (historical, not active defaults)

| Document | When to read |
|:--|:--|
| [V189 W&B live Runs Table + train/eval episodic reward](v189_wandb_live_runs_table_vi.md) | Giải quyết cột stale của V183, tạo Saved View 15 cột trực tiếp từ W&B Summary |
| [V188 W&B three-phase core + all details](v188_wandb_three_phase_core_details_vi.md) | TRAINING/EVAL/TEST: 6 KPI chính và bảo toàn mọi metric chi tiết |
| [V187 FASTGRID Episode X axis](v187_wandb_episode_x_axis_vi.md) | TRAINING Return/Discovery/Delivery theo Episode thật, kỹ thuật theo transitions thật |
| [V186 truthful TRAINING/EVAL/TEST W&B fixes](v186_wandb_truthful_training_eval_test_vi.md) | Adaptive smoothing theo số điểm, EVAL deferred thật, bỏ ScalarChart 0 giả |
| [V185 FASTGRID native W&B visual style](v185_fastgrid_native_wandb_style_vi.md) | Kế thừa source FASTGRID smoothing average 21/5, 3 phần, mọi metric hiện có |
| [V184 W&B metadata table fix](v184_wandb_run_table_metadata_vi.md) | Điền Kaggle URL, account, episodes và runtime trực tiếp từ tracker mới, không đổi kịch bản |
| [V183 Kaggle auto replay storage (cgroup RAM/disk fallback)](v183_kaggle_auto_replay_memory_vi.md) | Kaggle T4×2: 30 GiB quota, 500k FP32 replay, fail-closed disk fallback |
| [V182 Kaggle pip editable cwd fix](v182_kaggle_pip_cwd_debug_vi.md) | Kaggle notebook setup pip CWD, error logs và bản `.ipynb` trong Downloads |
| [V180 E4096/B8192 dual-GPU Kaggle profile](v180_e4096_b8192_kaggle_dual_gpu_vi.md) | Experimental V180 budget + split GPU0 Warp/GPU1 learner, Kaggle notebook |
| [V179 full-flow safety, Kaggle and Vast](v179_fullflow_safety_kaggle_vast_vi.md) | Launcher bug fixes, Train20k/Val100/Test1000, HF/W&B, recovery limitations |
| [V170 Vast environment audit](V170_VAST_NEW_MACHINE_FINAL_REAUDIT_VI.md) | Recorded Vast machine/runtime checks; verify against the actual GPU machine before running |
| [V175 W&B train/eval/test metrics](v175_wandb_train_eval_test_max_peaks_vi.md) | Experiment plot axes, monitoring and telemetry conventions |
| [V130 DS-only two-action freeze](V130_FINAL_DS_ONLY_2ACTION_HARDENING_AND_AUDIT_VI.md) | Earlier decision and reasoning for the two-motion-action scenario |
| [Project engineering contract](PROJECT_ENGINEERING_CONTRACT_20261125.md) | Source and reproducibility constraints, with older historical context |

## Repo entry points

| Goal | Location |
|:--|:--|
| Read the complete architecture | [Repository README](../README.md) |
| V196 experimental T4×2 GPU1 FP16 replay + BMM critics | [V196 fast T4×2 implementation](v196_fast_t4x2_gpu_replay_bmm_amp_vi.md) |
| V195 Kaggle 376600008 Train20k tracker overshoot fix | [V195 failure diagnosis & recovery](v195_kaggle_376600008_tracking_overshoot_fix_vi.md) |
| V194 Kaggle UI Run All shared actor + dual-GPU EVAL | [V194 Kaggle UI guide](v194_kaggle_ui_fullflow_shared_actor_dualgpu_vi.md), [V194 uploadable ipynb](../notebooks/UAV_V194_KAGGLE_UI_FULLFLOW_SHARED_MATD3_DUAL_GPU8192.ipynb.json) |
| V193 GPU0+GPU1 8192-env checkpoint pool diagnostic | [V193 dual GPU pool](v193_dual_gpu_8192_eval_pool_vi.md), [Kaggle V193](../notebooks/UAV_V193_E4096_B8192_DUAL_GPU8192_EVAL_POOL.ipynb.json) |
| V192 shared actor CTDE ablation (MATD3/MASAC) | [V192 shared actor guide](v192_shared_actor_matd3_masac_vi.md), [Kaggle V192 notebook](../notebooks/UAV_V192_E4096_B8192_SHARED_ACTOR_T4X2.ipynb.json) |
| V191 raw-first all training/EVAL plot sources | [V191 raw-first guide](v191_raw_first_train_eval_telemetry_vi.md), [Kaggle V191 notebook](../notebooks/UAV_V191_E4096_B8192_R500K_T4X2_RAW_FIRST_ALL_METRICS.ipynb.json) |
| V190 lossless TRAINING windows + audited Val100 | [V190 documentation](v190_lossless_episode_logging_eval_audit_vi.md), [Kaggle template](../notebooks/UAV_V190_E4096_B8192_R500K_T4X2_LOSSLESS_EPISODES.ipynb.json) |
| Dry-run or launch on Vast | [V179 launcher](../scripts/gpu/v176_deferred_launch.py) |
| Export a Kaggle notebook | [Notebook exporter](../scripts/maintenance/export_v179_kaggle_notebook.py) |
| Check source provenance | [Source SHA256 manifest](../SOURCE_SHA256_MANIFEST.json) |
| Run integrity tests | [Source manifest verifier](../scripts/maintenance/verify_source_manifests.py), [policy checker](../scripts/maintenance/check_project_policy.py) |

## Historical reference — not active configuration

- [Original long README before V179 presentation cleanup](archive/README_HISTORICAL_BEFORE_V179_CLEANUP.md) — unchanged archival copy, older release narratives and command examples.
- [V128 start-here audit](archive/README_START_HERE_V128_VI.md), [V119 release notes](archive/V119_RELEASE_README_VI.md), [V121 release notes](archive/V121_RELEASE_README_VI.md).
- [V170 audit report](V170_VAST_NEW_MACHINE_FINAL_REAUDIT_VI.md) and other versioned reports under [`docs/`](./), [`audits/`](../audits/) and [`reports/`](../reports/).

**Historical V179 evidence only:** 1,174 tests passed in a V179 Vast regression session on 30 Nov 2026. For the current V267 scenario see its configuration decision above; the V255 GPU audit is historical; no complete Train20k/Val100/Test1000 or learner convergence has been established.
