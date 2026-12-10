# V382 Step12 — D2-C19: BatchNorm buffers incompatible with parameters-only vmap

`core/parallel_critics.py:critic_values` stacks `named_parameters` but not `named_buffers` for a `torch.vmap(functional_call(...))`. Stateful `RolloutBatchNorm1d` has per-critic running mean/var/track counters; vmap with `strict=True` raises missing-buffer RuntimeError. Even if strict were removed, using critic[0]'s buffers for all critics would silently mix their statistics. This is an optional original MATD3 configuration (`critic_batch_norm=True`, `runtime.vectorize_critics=True`), not the active V379 HybridMATD3.

**RED:** requested both options in `LearnerConfig.validate()` and expected an actionable error, but configuration was accepted; direct `critic_values` with batchnorm instead crashed `functional_call` in train **and eval**. Baseline non-BN vmap matched normal sequential values.

**Fix:** fail closed before training in MATD3 configuration validation, and independently in low-level `critic_values` when any stateful buffers are detected under vectorized mode. The user must explicitly choose `vectorize_critics=False` for BatchNorm, or remove BatchNorm. Do not silently downgrade to sequential execution or drop per-critic running statistics. Non-BN vmap and sequential BatchNorm remain supported.

**GREEN:** 29 selected tests passed including direct train/eval guard, non-BN numerical parity, V82 configuration and MATD3 reference tests. First regression run omitted PYTHONPATH and had two environment-only import failures; rerun with proper research PYTHONPATH passed 29/29. CPU only; GPU not tested.

Restore: `git show 459d29d:uav_network/algorithms/core/parallel_critics.py` and `.../configuration/schema.py`.
