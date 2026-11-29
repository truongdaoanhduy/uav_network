# V151 conflict/residual risk audit — 29/11/2026
Status labels: FIXED_BY_V151, PASS_GPU_SMOKE, OPEN, SCIENTIFIC_LIMITATION, NOT_YET_TESTED. Do not equate all 48 V150 audit catalog items with confirmed runtime crashes.

| ID | Risk / root cause | Status | Evidence, what remains |
|---|---|---|---|
| A01 | V149 --baseline-mode default hybrid, generic MATD3/MASAC has learned radio destination branch; user wanted 2D XY-only canonical fixed communication | FIXED_BY_V151 | V151 default and hard reject hybrid; V149 original frozen |
| A02 | V149 --steps=900 is vector steps, not completed episodes; default V103 horizon900 | FIXED_BY_V151 | Actual CompletedEpisodeTracker before auto-reset; target >=20000, per-episode max1000 runtime |
| A03 | V149 default validation 4/disabled and final heldout0 | FIXED_BY_V151 | V151 val100 every1000 completed TRAIN episodes, final1000; smoke val4/test4 intentionally short |
| A04 | V149 final heldout tests last model, not best-validation policy | FIXED_BY_V151 | V151 reloads best validation .pt for heldout test |
| A05 | Unbounded immutable validation snapshots can exhaust disk | FIXED_BY_V151_MODEL_ONLY | keep3 snapshots + best + final, independent SHA for immutable snapshot |
| A06 | Full-state reproducible resume with replay500k CPU + Warp world + RNG can cost 12+GiB; disk32GiB may fill during atomic rewrite | OPEN_CRITICAL | V151 checkpoint_interval0; model-only cannot EXACT resume; expand persistent disk and check parity |
| A07 | Vast WANDB_API_KEY absent; online Forge cannot be claimed | OPEN_CONFIG | W&B offline .wandb file genuinely created; cloud run ID not authenticated or verified |
| A08 | Vast HF_TOKEN absent; no HF online upload | OPEN_CONFIG | 5 real HF-eligible ZIP shards+SHA locally, uploaded_shards0 |
| A09 | User reference screenshot normalized episodic return Y~0.9, but UAV raw returns are in custom reward units | SCIENTIFIC_LIMITATION | Do not rename raw to normalized; fixed external anchors only; raw and EMA plot supported |
| A10 | User shared 4 algorithms IQL, MAPPO, VDN, IPPO curve; V151 code runs MATD3 and MASAC only | SCIENTIFIC_LIMITATION | Do not manufacture missing curves; labels MATD3/MASAC |
| A11 | User wants 1 training seed only; screenshot shows uncertainty bands from multiple runs | SCIENTIFIC_LIMITATION | No cross-training-seed CI, only n=1 pilot; do not use 100 validation episodes as 100 independent training seeds |
| A12 | Horizon1000 runtime differs V103 frozen horizon900 | OPEN_SCIENTIFIC_PROTOCOL | V103 SHA unchanged; runtime override in run identity, cannot directly compare old horizon900 |
| A13 | Runner V151 649 lines exceeds project MAX_SOURCE_LINES 500 policy, existing V149 550+ lines also violates | OPEN_POLICY | Need later refactor into <=500-line helpers with behavior parity tests, no policy relaxation |
| A14 | V150 regression 10 FAIL, 33 skipped | OPEN_REGRESSION | 4 exact count30 vs new extensions34, 2 V127 output fixtures absent, 1 V136 lineage report absent, 3 full source-line policy failures; V151 tests15/15 pass but did not eliminate old debt |
| A15 | V149 MASAC per-agent-alpha opt-in used by V151 launcher; MATD3 remains canonical, not algorithmically symmetric | OPEN_METHODOLOGY | Label MASAC as V149-masked-alpha variant; A/B with canonical after pilot before head-to-head paper claims |
| A16 | MATD3 canonical dead-UAV actor mask path previously nonzero gradient, MASAC V149 mask opt-in | OPEN_ALGORITHM | Do not claim dead-agent bug eliminated MATD3; V147 masked ablation later |
| A17 | Training U4 increases optimizer calls from old V149 default U1 but old Forge run E4096/B8192 not reproduced | OPEN_COMPARABILITY | Actual E1024/B2048/R500K U4, full run ~79492 optimizer updates if no early termination |
| A18 | Torch CUDA memory stats do not include all direct Warp-managed allocations | OPEN_MEASUREMENT | Track nvidia-smi/system VRAM and CPU RSS in addition to torch.cuda max |
| A19 | 1 seed train44 but distinct evaluation world seed100044 and test world seed200044 | FIXED_BY_V151 | Those are environment seeds, NOT multi-seed training |
| A20 | One evaluation validation checkpoint in 8-step smoke cannot demonstrate a learning curve | OPEN_UNTIL_LONG_RUN | Plot CSV, PNG SVG from actual 1 point; require >=2 real points for plot convergence |
| A21 | V151 runner horizon1000 physically stepped on GPU E64 no learner updates; E1024 horizon8 updated optimizer U4 | PARTIAL_GPU_PASS | E1024/H1000/U4 long run in progress, convergence and OOM not yet established |
| A22 | CPU replay500k ~12+GiB and 31GiB RAM, no swap, risk OOM at peak optimizer/checkpoint | RESOURCE_RISK | Dedicated venv; replay CPU, no full-state checkpoint; monitor CPU MemAvailable, cgroups, GPU |
| A23 | Event-driven fixed comm is NOT learned relay selection or transmit power control | SCIENTIFIC_LIMITATION | V103 enable_peer_dissemination=false, TX power0.1W fixed and no third learned action; describe paper accurately |
| A24 | Warp DCF surrogate vs full UavNetSim SimPy MAC not fully validated stochastic parity | OPEN_SCIENTIFIC_VALIDATION | Cite surrogate, don't claim full byte-for-byte IEEE802.11/SimPy equivalence |
| A25 | V149 DS high-conflict float64 reference is separate from frozen Warp kernel | OPEN_NUMERICAL_VALIDATION | GPU parity and adversarial high-conflict tests needed before DS math claims |
| A26 | Snapshot retention deletes older model files while validation JSONL contains their recorded SHA/path | EXPECTED_BENCHMARL_RETENTION | Plot uses immutable JSONL metrics and actual checkpoint SHA metadata, old policy may no longer be reloadable |
| A27 | Training curve x must be actual world transitions = vector steps x envs, cannot multiply by 6 agents | FIXED_BY_V151 | Per-point validation JSONL checks x equality; plot and W&B both use same x |
| A28 | Model-only snapshot includes optimizer state but not frozen replay, world, RNG; restart using it changes training trajectory | OPEN_SCIENTIFIC_LIMITATION | Cannot promise bitwise resume or statistically uninterrupted run |
| A29 | W&B offline binary and HF zipped JSONL not same thing as remote availability | VERIFIED_OFFLINE_ONLY | Cloud sinks status tracked via mirror_report, no invented URLs |
| A30 | Old W&B Forge run e079eace cannot be accessed fully from current authenticated context | UNVERIFIED_HISTORICAL_SETUP | Only infer from run title E4096/U4/B8192/seed44, not its complete panels or snapshot setup |
| A31 | Native BenchMARL samples frames/evaluation_interval vs V151 episodes cadence | DESIGN_DEVIATION_DOCUMENTED | Both record true transitions; V151 adaptive checkpoint spacing in x-axis if episodes terminate early |
| A32 | Log resumption after interpreter/Vast stop may have incomplete last JSONL trailing line | PARTIALLY_HANDLED | mirror reads only complete newline records, byte offsets, catches truncation; exact remote upload retry needs live HF testing |
| A33 | W&B process writes W&B offline by default when no token, though user specifically requests online | OPEN_AUTH | Long run launched --offline-ok explicitly; can sync W&B later with valid auth |
| A34 | HF model files best/final/3 most recent can consume 0.9GiB per algorithm | RESOURCE_RISK | MASAC model each ~183MB; 2 methods ~1.8GiB plus logs/optimizer journals, check disk |
| A35 | Training original V149 default --compile-networks=True could peak GPU memory | MITIGATED_V151 | V151 disabled torch.compile by default for reproducible RTX3060, not a claim of faster throughput |
| A36 | MASAC alpha/value collapse previously seen in V141 experiments | NOT_YET_TESTED_LONG_RUN | 8-step CUDA finite losses only, do not claim no later divergence |
| A37 | Scalar W&B optimization metrics stream may have tens of thousands of rows | MITIGATED_V151 | Forensic JSONL lossless all updates; W&B sampled stride10 vector steps, can be sparser due multiple U4 updates at same x |
| A38 | HF ZIP progress/reward/optimizer shards periodic local archive plus one upload per shard can hit API/disk limits | RESOURCE_RISK | Default archive every600 seconds, archive SHA names, token missing so remote rate limit untested |
| A39 | Test final 1000 episodes with E1000 on RTX3060 may peak GPU RAM | NOT_YET_TESTED | Heldout smoke4, V133 E4096x900 Warp-only prior, E1000 final with learner GPU not yet tested |
| A40 | Setting test/eval horizon=1000 and training horizon=1000 may terminate early | CORRECT_SEMANTICS | Episode max1000, actual completed counts, no fake forced1000 when world naturally done |
| A41 | 1000-step vs900-step rollout may produce different DS coverage, reward, GCS delivery and value targets | DESIGN_DEVIATION_DOCUMENTED | Frozen source files unchanged, runtime override in results provenance |
| A42 | Validation every1000 completed episodes yields ~20 curve points, screenshot may show denser time series | PLOT_LIMIT | CLI can change cadence to 250 at cost increased eval compute; do not interpolate data to appear dense |
| A43 | Last model vs best selection metrics not directly comparable unless checkpoint identity recorded | FIXED_BY_V151 | heldout_test_model_selection, heldout_test_checkpoint metadata |
| A44 | Deterministic validation samples seeded fixed world scenarios; repeated peeking over training risks overfit | OPEN_METHODOLOGY | Final heldout disjoint; no test for checkpoint selection, note multiple comparisons and single seed |
| A45 | Native game action x/y vs raw safety shield action discrepancy | OPEN_SCIENTIFIC_FORMULATION | Replay raw SHIELDED_ENVIRONMENT_MDP; shield_cost recorded; no claim shield not affecting training |
| A46 | Truncated vs terminated Bellman handling at time limit1000 | OPEN_SCIENTIFIC_FORMULATION | V149 term replay without trunc; continuing vs finite horizon semantics need paper statement |
| A47 | Frozen source read-only but builder writes a new V151 script in source if installed | MAINTENANCE_CONTRACT | Anchored generated SHA, fails on source drift, original V149 and canonical never overwritten |
| A48 | 20k completed episodes do not guarantee algorithm has converged or achieved 90%+ normalized scores screenshot | OPEN_EMPIRICAL | Must interpret actual validation returns, delivery/coverage, and safety, no fabricated success claims |

## Commands to reproduce evidence
- Local V151 unit tests: python -m pytest -q tests/test_v151_episode_benchmarl.py
- Source transform: python build_v151.py --repo source --report reports/patch_provenance.json
- Full training driver: python source/scripts/gpu/v151_launch.py --algorithm both --execute --offline-ok
- Curve from actual two result.json files: python source/scripts/gpu/v151_plot.py --run MATD3:<file> --run MASAC:<file> --output-dir <directory>
- Original V150 audit findings with file:line: prior V150 full source audit ZIP under GitHub branch audit/v150-full-source-48-conflicts-new-vast-20261129; this report documents V151 deltas and remaining issues.
