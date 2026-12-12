# V382 Step14 — D2-C20: empty-gradient actor norm device under AMP

`uav_network/algorithms/core/precision.py:_total_norm([])` returns a CPU scalar even when the learner's parameters/other actor gradients are on CUDA. The grouped actor AMP code stacks all norms with `torch.stack(norms)`; mixing a CPU zero and a CUDA norm causes a device mismatch. This is a conditional AMP/partial-grad defect, not proven to affect the current CPU-only Neighbor82 rollout.

**RED:** focused tests for a non-CPU (`meta`) empty-gradient device, a regular CPU nonempty norm and a CPU empty norm all failed because `_total_norm()` did not accept an explicit device (and its empty result defaulted to CPU). PyTorch meta serves as a strict placement oracle without claiming CUDA execution.

**Fix:** make `device` explicit; return `torch.zeros((),dtype=float32,device=device)` when no gradients; continue using the existing public `get_total_norm` for nonempty gradients. `MixedPrecision._step` passes its `self.device` when aggregating per-actor norms. This preserves existing gradient values and prevents the empty-list CPU fallback. Do not force all active gradients to CPU or copy norms to host: that would introduce synchronization and device transfer overhead.

**GREEN:** 24 selected tests passed, 2 skipped (precision, V82 regressions). CUDA AMP with a truly empty optimizer gradient group is not available in Sandbox and remains a required GPU regression test; note a separate `GradScaler` empty-optimizer `found_inf` condition may need guard if a real CUDA run triggers it. This patch establishes correct placement but does **not** claim full GPU replay/training parity.

Restore: `git show 1ec42a2:uav_network/algorithms/core/precision.py`.
