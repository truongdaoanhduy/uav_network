# V383 — independent sequential CPU audit, fixes and remaining gates (2026-12-10)

## What was actually verified

- **Source and provenance:** immutable V382 base `10403e81e139f701a79aff172b344faed553edb3`, working branch `audit/v383-sequential-cpu-fixes-20261210`. Frozen V379 and V382 branches/worktrees untouched. `third_party/UavNetSim` follows pinned source `c2703f24eb58cdb557a5f67ded5c7b0368a964ed`; archived source is bundled even though this shallow worktree does not initialize its Gitlink.
- **Original audit:** 116 *claims*, not 116 independently reproduced failures; original `ORIGINAL_116_CLAIMS.csv` included unchanged. For every ID consult `116_ISSUE_V383_INDEPENDENT_ADJUDICATION.csv` and the reason / code commit / log reference there. Labels describe bounded **CPU** evidence, not full independent validation of every subpart.
- **RED/GREEN:** retained per-step logs 001–056 and test scripts. New 2026-12-10 fixes include exact one-hop GCS request accounting, default/explicit ACK power, 8 ACK sidecars, ACK CCA power, dead radio energy, reserve retirement, packet/HELLO ordering, cross-window SINR, replay, optimizer/checkpoint, MASAC clocks and MATD3 executable categorical one-hot target. Source parity is scoped: `Channel._evaluate` resolves gain at decode time; no full packet-trace equality claim.
- **Clean new regression:** `058_v383_new_all_final.log` reports **127 passed** (CPU). No GPU tests executed.
- **Original wide V3xx regression:** `v3_regression_full.log` reports **1104 passed, 26 failed, 68 skipped** (1198 total). Twenty failures were frozen historic SHA/ancestor provenance checks requiring original source bytes or unavailable shallow Git commits, *not* current V383 functional regressions. These tests are retained unchanged. Five CCA mismatches were also present in the unchanged V382 baseline and came from invalid test fixtures (no live, routable packet); corrected fixtures in V383 yielded 10 CPU passes/10 CUDA skips. One `learner_device` error was masked by replay preflight and is fixed. No old frozen gate hashes were overwritten to fake passing attestations.
- **Current wide regression with 20 explicit historic exclusions:** See `059_exclusions_and_command.json`, `059_v3_regression_current_filtered.log` and `.xml`; no opaque skip, all exclusions enumerated. The final recorded CPU result is **1,112 passed, 68 skipped, 20 explicitly deselected, 0 failed** (173.70 seconds). The 20 deselected IDs are enumerated exactly in the accompanying JSON and are historical SHA/source-ancestor assertions, not ignored functional MAC/PHY cases.
- **CPU actual rollouts:** `055_cpu_1001_step_neighbor82.log` and `v383_cpu_1001_step_neighbor82.json`: Neighbor82 HELLO82, fixed 100mW eval, 1 environment, 1,001 vector steps, 1,001 replay transitions, no MAC overflow; one captured episode terminated at step 529. This is *not* a 1,001-step episode or a 20,000-episode training run. `057_cpu_train_4env_16step.log` and `v383_cpu_train_4env_16step.json`: 4 environments × 16 steps, actual CPU MATD3 learner with learned HELLO/DATA power, 64 transitions, 15 gradient updates, finite last reported critic loss, no MAC overflow. No CUDA and no convergence assertion.
- **Exact resume:** tests compare uninterrupted CPU rollout against split save/reload for world, tensor replay, learner weights, Adam states and RNG. Held-out multi-seed evaluation remains open.

## Scientific source distinctions that must not be silently changed

Zhang et al., *IEEE Transactions on Intelligent Vehicles* (2024), DOI `10.1109/TIV.2024.3352581`: Eq.(28) rewards each below-to-above belief threshold crossing, **not** an ever-found/ground-truth latch. Eq.(26) uses local cell F/U observation, so an assertion that one cell is necessarily an implementation mistake is unsupported. Team reward in centralized training is not itself an Actor-observation leak. Source counterexamples are in `tests/test_v383_zhang_claim_counterexamples.py`.

Xue et al., *Electronics* (2026), DOI `10.3390/electronics15091875`: AoI-weighted DS is a distinct experimental condition, not automatically active when `ds_aoi_eta=0`. Active Neighbor82 uses `static_raw_count=True` (raw DS counts), even though `aoi_ewma=True` appears in neighboring settings. Blind `/256` on active DS fields is incorrect; optional nonraw AoI paths remain to test.

UavNetSim upstream: `https://github.com/Zihao-Felix-Zhou/UavNetSim`, pinned commit above. Its ACK PHY transmissions may be independent sidecars and it evaluates interference with gain at packet decoding; imposing half-duplex serialization or desired-signal time integration would **depart** from pinned source. Claiming physical realism or byte-for-byte equivalence requires a separate experimental contract and packet traces.

## Open work and release limits

The adjudication matrix deliberately leaves the following unresolved categories: optional moving PHY 10ms/100ms energy and ACK airtime; source packet-event trace parity under mobility, collision and multi-channel interference; sensor/obstacle/blackout optional semantics and no-shield swept paths; reward hacking under repeated sensing/relay, AoI/DS nonraw configuration; legacy baselines and CUDA behavior; complete 20,000-episode multi-seed training and held-out evaluation.

A clean 127-test V383 subset and small CPU pilot are **not** permission to run or claim a CUDA parity experiment. `FIX_REPRODUCED_CPU` means an explicit CPU regression guards the addressed mechanism, not that the entire possibly compound original audit title has been closed. Preserve V379/V382 scientific baseline SHA manifests and do not update them to V383 code.

## Reproduce

```bash
cd /path/to/V383_FULL_SOURCE
python -m venv .venv  # or use your existing project environment
# Install the project's pinned dependencies as specified in the repository.
export PYTHONPATH="$PWD/research/zhang_xue/src:$PWD"
python -m pytest -q tests/test_v383*.py
python scripts/gpu/train_one_hop_power_v365.py --envs 4 --steps 16 --batch 8 --replay-capacity 128 --learning-starts 0 --power-mode learned_both --hello-frame-bytes 82 --neighbor82-v377 --actor-obs-mode compact90 --output cpu_training.json
```

The full artifact contains repository source, pinned UavNetSim source, all included evidence, exact run outputs and SHA-256 manifest. The embedded `.git` history is **not** needed to run tests, but historic gate tests requiring old ancestor objects cannot be re-run from a standalone ZIP; use the original Git repository for those tests.
