# V382 Step09 — D3-C03: Transmitted per-frame RF power drives PHY SINR

**Parent:** V382 Step08 `a5d07aef8b99681c9683d9d5086377b99c5a77b2`.

## Root cause and RED
`kernels/mac_v67.py:_v337_main_tx_w` used `s.frame_tx_power` only when `hello_power_control!=0`; when DATA-only power learning was enabled but HELLO power learning disabled, the PHY helper returned global `base_w` even though `_start_v67` had snapshot the actual frame-specific 25–100 mW TX power. Similarly, source-mode ACK with nonbaseline fixed TX power could be evaluated at baseline RF. This could distort interference, SINR and success/CCA in partial-power ablations.

A direct Warp kernel test for mode-2 source MAC, saved frame power 25mW, baseline 100mW: `hello=0,data=1` and `hello=0,data=0` both returned 100mW before patch instead of 25mW. Cases with HELLO control already enabled were correct. This is not a proof that the normal learned_both V379 flow was broken: it enables HELLO control; the defect affects other supported configurations.

## Fix
Use the saved `frame_tx_power` for **source mode 2** or when either learned power control is enabled, and retain the legacy mode-0/1 no-power-control `base_w` fallback. Source-mode MAC already snapshots the real power on every TX start; it is the correct reference, not a new power decision.

Rejected: forcing `hello_power_control=True` in data-only ablations (changes intended experiment); changing global `tx_p` (changes all simultaneous links); treating all frames as DATA power (breaks ACK). No other PHY or energy function changed.

## Verification
- RED: 2/5 tests failed for DATA-only and source ACK-only mocked active frame power.
- GREEN: **54 selected tests passed**, including HELLO, DATA, ACK power regression and Neighbor82 route/MATD3 pilot.
- CUDA source-event and full UavNetSim packet parity not run; long-run performance effects remain unmeasured.
- Restore parent: `git show a5d07ae:research/zhang_xue/src/zhang_xue/gpu/kernels/mac_v67.py`.
