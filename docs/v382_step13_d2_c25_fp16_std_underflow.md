# V382 Step13 — D2-C25: prevent FP16 underflow in Gaussian actor density

The `HybridActor.sample()` in `uav_network/algorithms/core/models.py` applied `exp(log_std)` in the linear head's dtype. FP16 cannot represent `exp(-20)` and creates `std=0` followed by `Normal.log_prob` NaN/Inf, disabling MASAC updates when the log-std head saturates near its permitted lower bound.

**RED:** a real CPU half-precision `HybridActor` with log-std bias -20 returned an all-NaN log-prob tensor (six samples), while equivalent FP32 produced finite values. This demonstrates IEEE FP16 underflow without requiring CUDA.

**Fix:** evaluate the Gaussian distribution in FP32: cast mean and unclamped log-std outputs from the half-precision heads to float32, clamp to the original [-20,2] in FP32, then `exp()` and form the Normal distribution. FP32 casts are differentiable, retain learned parameters, and avoid reducing the original exploration variance range. Do not simply change `LOG_STD_MIN=-20` to `-10`, which changes policy family and entropy optimization.

**GREEN:** FP16 extreme-std sampled and deterministic actions have finite log-probs and gradients. Selected core/MASAC/V82 regressions 30 passed. First run omitted research PYTHONPATH (collection import error); rerun with correct environment passed. CUDA autocast and end-to-end FP16 training not tested in this CPU Sandbox.

**Restore:** `git show 28194ad:uav_network/algorithms/core/models.py`.
