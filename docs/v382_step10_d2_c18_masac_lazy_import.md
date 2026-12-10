# V382 Step10 — D2-C18: cyclic VanillaMASAC import order

**Before:** `uav_network.algorithms.baselines.vanilla_masac` imports base network classes from `vanilla.py`, which eagerly imports `VanillaMASAC` from the still-partially-initialized `vanilla_masac` module at its end. In a fresh Python interpreter, `import vanilla_masac` fails with `ImportError: partially initialized module`; `import vanilla` happened to work depending on order.

**Fix:** remove the eager back-import at the bottom of `vanilla.py`; implement a module-level `__getattr__` that lazily resolves only the public `VanillaMASAC` and `VanillaStochasticHybridActor` legacy names. It retains backwards-compatible `from vanilla import VanillaMASAC` and does not make `vanilla_masac` depend on an incomplete module.

**Why not duplicate classes or change import path everywhere?** Duplicating MASAC logic creates diverging model versions. Mass refactoring users of existing public API risks unrelated baselines; a two-name lazy import provides the same symbols without eager cycle.

**RED:** 3/5 independent subprocess import-order tests failed before repair. **GREEN:** 31 passed, including five fresh-interpreter import permutations and selected BenchMARL/MATD3 regressions. The actual V379 entrypoint uses `HybridMATD3V344` not `VanillaMASAC`; the failure was for optional MASAC imports, not the active Neighbor82 training flow. GPU/training parity not claimed.

**Restore:** `git show 5fcd5a8:uav_network/algorithms/baselines/vanilla.py`.
